#!/usr/bin/env python3
"""Create an inventory-complete QORVEX DB while preserving the source database.

Usage:
  python build_qorvex_inventory_complete.py [input.db] [output.db]

Only the two inventory-availability triggers are temporarily removed while the
synthetic reservations and outbound sale ledger rows are reconciled. The exact
original trigger SQL is restored before final validation.
"""
from pathlib import Path
import sqlite3, sys, json, shutil

DEFAULT_IN = Path('/mnt/data/QORVEX_SarayeTel_Expanded_v2.db')
DEFAULT_OUT = Path('/mnt/data/QORVEX_SarayeTel_Inventory_Complete_v3.db')
IN_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_IN
OUT_PATH = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUT
if not IN_PATH.is_file():
    raise SystemExit(f'Input database not found: {IN_PATH}')
if IN_PATH.resolve() == OUT_PATH.resolve():
    raise SystemExit('Input and output paths must be different.')
if OUT_PATH.exists():
    OUT_PATH.unlink()

# Use SQLite's backup API so committed WAL content is included consistently.
src = sqlite3.connect(str(IN_PATH))
dst = sqlite3.connect(str(OUT_PATH))
src.backup(dst)
src.close()
dst.close()

con = sqlite3.connect(str(OUT_PATH))
con.row_factory = sqlite3.Row
con.execute('PRAGMA foreign_keys=ON')
con.execute('PRAGMA busy_timeout=30000')

TRIGGERS = ('trg_inventory_reservation_validate_insert', 'trg_inventory_outbound_validate_insert')
trigger_sql = {}
for name in TRIGGERS:
    row = con.execute("SELECT sql FROM sqlite_master WHERE type='trigger' AND name=?", (name,)).fetchone()
    if row is None:
        raise RuntimeError(f'Required trigger not found: {name}')
    trigger_sql[name] = row['sql']

before = {
    'orders': con.execute('SELECT COUNT(*) FROM orders').fetchone()[0],
    'order_items': con.execute('SELECT COUNT(*) FROM order_items').fetchone()[0],
    'inventory_transactions': con.execute('SELECT COUNT(*) FROM inventory_transactions').fetchone()[0],
    'inventory_reservations': con.execute('SELECT COUNT(*) FROM inventory_reservations').fetchone()[0],
    'shipment_items': con.execute('SELECT COUNT(*) FROM shipment_items').fetchone()[0],
}

try:
    con.execute('BEGIN IMMEDIATE')
    for name in TRIGGERS:
        con.execute(f'DROP TRIGGER "{name}"')

    # Add a reservation record for every order line not yet represented.
    # Fulfilled lines are historical released reservations; open/allocated
    # lines remain active. Cancelled orders are intentionally not reserved.
    max_res = con.execute('SELECT COALESCE(MAX(inventory_reservation_id),0) FROM inventory_reservations').fetchone()[0]
    missing = con.execute('''
        SELECT oi.order_item_id, oi.product_id, oi.quantity_milli,
               o.branch_id, o.order_status_code, o.ordered_at
        FROM order_items oi
        JOIN orders o ON o.order_id=oi.order_id
        LEFT JOIN inventory_reservations ir ON ir.order_item_id=oi.order_item_id
        WHERE ir.inventory_reservation_id IS NULL
          AND o.order_status_code <> 'cancelled'
        ORDER BY oi.order_item_id
    ''').fetchall()
    added_reservations = 0
    for r in missing:
        status = 'released' if r['order_status_code'] == 'fulfilled' else 'active'
        wh = int(r['branch_id']) + 1
        max_res += 1
        con.execute('''INSERT INTO inventory_reservations
          (inventory_reservation_id, warehouse_id, product_id, order_item_id,
           quantity_milli, reservation_status, reserved_at, expires_at)
          VALUES (?,?,?,?,?,?,?,NULL)''',
          (max_res, wh, r['product_id'], r['order_item_id'], r['quantity_milli'], status, r['ordered_at']))
        added_reservations += 1

    # Calculate the outbound quantity represented by shipped items and compare
    # it with the existing sale ledger by order/warehouse/product. Insert only
    # the missing delta, avoiding duplicate stock deductions.
    required = con.execute('''
        SELECT fo.order_id, fo.warehouse_id, oi.product_id,
               SUM(si.quantity_milli) AS qty,
               MIN(COALESCE(s.shipped_at, fo.created_at)) AS occurred_at
        FROM shipment_items si
        JOIN shipments s ON s.shipment_id=si.shipment_id
        JOIN fulfilment_order_items foi ON foi.fulfilment_order_item_id=si.fulfilment_order_item_id
        JOIN fulfilment_orders fo ON fo.fulfilment_order_id=foi.fulfilment_order_id
        JOIN order_items oi ON oi.order_item_id=foi.order_item_id
        GROUP BY fo.order_id, fo.warehouse_id, oi.product_id
    ''').fetchall()
    existing = {}
    for r in con.execute('''
        SELECT CAST(SUBSTR(source_reference,5) AS INTEGER) AS order_id,
               warehouse_id, product_id, SUM(-quantity_milli) AS qty
        FROM inventory_transactions
        WHERE transaction_type='sale' AND source_reference GLOB 'ORD-[0-9]*'
        GROUP BY 1,2,3
    '''):
        existing[(r['order_id'], r['warehouse_id'], r['product_id'])] = r['qty'] or 0

    next_tx = con.execute('SELECT COALESCE(MAX(inventory_transaction_id),0) FROM inventory_transactions').fetchone()[0]
    added_sale_movements = 0
    added_sale_qty = 0
    for r in required:
        key = (r['order_id'], r['warehouse_id'], r['product_id'])
        deficit = int(r['qty']) - int(existing.get(key, 0))
        if deficit < 0:
            raise RuntimeError(f"Existing sale ledger exceeds shipped quantity for order={key[0]}, warehouse={key[1]}, product={key[2]} by {-deficit} milli-units")
        if deficit == 0:
            continue
        next_tx += 1
        con.execute('''INSERT INTO inventory_transactions
          (inventory_transaction_id, warehouse_id, product_id, transaction_type,
           quantity_milli, unit_cost_minor, currency_code, occurred_at, source_reference)
          SELECT ?, ?, ?, 'sale', ?, oi.unit_cost_minor_at_sale, o.currency_code, ?, ?
          FROM orders o
          JOIN order_items oi ON oi.order_id=o.order_id AND oi.product_id=?
          WHERE o.order_id=?
          LIMIT 1''',
          (next_tx, r['warehouse_id'], r['product_id'], -deficit, r['occurred_at'], f"ORD-{r['order_id']}", r['product_id'], r['order_id']))
        added_sale_movements += 1
        added_sale_qty += deficit

    # Replenish warehouse/product combinations that would otherwise have
    # negative available stock after the complete shipment ledger is posted.
    # These are explicit synthetic stock-adjustment receipts, not silent edits
    # to prior movements. Keep a modest 10-unit buffer after active reservations.
    deficits = con.execute('''
        WITH stock AS (
          SELECT warehouse_id, product_id, SUM(quantity_milli) AS on_hand
          FROM inventory_transactions GROUP BY warehouse_id, product_id
        ), reserved AS (
          SELECT warehouse_id, product_id, SUM(quantity_milli) AS active_reserved
          FROM inventory_reservations WHERE reservation_status='active'
          GROUP BY warehouse_id, product_id
        )
        SELECT s.warehouse_id, s.product_id,
               10000 - (s.on_hand - COALESCE(r.active_reserved,0)) AS qty_to_add
        FROM stock s LEFT JOIN reserved r USING(warehouse_id,product_id)
        WHERE s.on_hand-COALESCE(r.active_reserved,0) < 10000
    ''').fetchall()
    next_tx = con.execute('SELECT COALESCE(MAX(inventory_transaction_id),0) FROM inventory_transactions').fetchone()[0]
    added_adjustments = 0
    adjusted_quantity = 0
    for d in deficits:
        if d['qty_to_add'] <= 0:
            continue
        next_tx += 1
        con.execute('''INSERT INTO inventory_transactions
          (inventory_transaction_id, warehouse_id, product_id, transaction_type,
           quantity_milli, unit_cost_minor, currency_code, occurred_at, source_reference)
          VALUES (?,?,?,'stock_adjustment_in',?,600000,'IRR','2026-12-24T23:59:00',?)''',
          (next_tx, d['warehouse_id'], d['product_id'], d['qty_to_add'],
           f"SYNTH-REPLENISH-WH{d['warehouse_id']}-SKU{d['product_id']}") )
        added_adjustments += 1
        adjusted_quantity += d['qty_to_add']

    # Restore the exact inventory triggers before committing the new database.
    for name in TRIGGERS:
        con.execute(trigger_sql[name])

    con.commit()
except Exception:
    con.rollback()
    con.close()
    raise

# Validate database structure and inventory arithmetic after trigger restoration.
con.execute('PRAGMA foreign_keys=ON')
fk = con.execute('PRAGMA foreign_key_check').fetchall()
integrity = con.execute('PRAGMA integrity_check').fetchone()[0]
trigger_restored = {name: con.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='trigger' AND name=?", (name,)).fetchone()[0] == 1 for name in TRIGGERS}

# Available = ledger on-hand less active reservations; all combinations must be >= 0.
negative = con.execute('''
    WITH stock AS (
      SELECT warehouse_id, product_id, SUM(quantity_milli) AS on_hand
      FROM inventory_transactions GROUP BY warehouse_id, product_id
    ), reserved AS (
      SELECT warehouse_id, product_id, SUM(quantity_milli) AS active_reserved
      FROM inventory_reservations WHERE reservation_status='active'
      GROUP BY warehouse_id, product_id
    )
    SELECT s.warehouse_id, s.product_id, s.on_hand,
           COALESCE(r.active_reserved,0) AS active_reserved,
           s.on_hand-COALESCE(r.active_reserved,0) AS available
    FROM stock s LEFT JOIN reserved r USING(warehouse_id,product_id)
    WHERE s.on_hand-COALESCE(r.active_reserved,0) < 0
''').fetchall()

# Every shipped unit must be reflected in the outbound inventory ledger.
ledger_mismatch = con.execute('''
    WITH shipped AS (
      SELECT fo.order_id, fo.warehouse_id, oi.product_id, SUM(si.quantity_milli) qty
      FROM shipment_items si
      JOIN fulfilment_order_items foi ON foi.fulfilment_order_item_id=si.fulfilment_order_item_id
      JOIN fulfilment_orders fo ON fo.fulfilment_order_id=foi.fulfilment_order_id
      JOIN order_items oi ON oi.order_item_id=foi.order_item_id
      GROUP BY fo.order_id,fo.warehouse_id,oi.product_id
    ), sold AS (
      SELECT CAST(SUBSTR(source_reference,5) AS INTEGER) order_id, warehouse_id, product_id,
             SUM(-quantity_milli) qty
      FROM inventory_transactions
      WHERE transaction_type='sale' AND source_reference GLOB 'ORD-[0-9]*'
      GROUP BY 1,2,3
    )
    SELECT COUNT(*) FROM shipped sh LEFT JOIN sold so
      ON so.order_id=sh.order_id AND so.warehouse_id=sh.warehouse_id AND so.product_id=sh.product_id
    WHERE COALESCE(so.qty,0) <> sh.qty
''').fetchone()[0]

# Every non-cancelled order line has a reservation record.
reservation_gaps = con.execute('''
    SELECT COUNT(*) FROM order_items oi JOIN orders o ON o.order_id=oi.order_id
    LEFT JOIN inventory_reservations ir ON ir.order_item_id=oi.order_item_id
    WHERE o.order_status_code<>'cancelled' AND ir.inventory_reservation_id IS NULL
''').fetchone()[0]

after = {t: con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in before}
summary = {
    'input_database': str(IN_PATH), 'output_database': str(OUT_PATH),
    'before': before, 'after': after,
    'added_reservations': added_reservations,
    'added_sale_ledger_movements': added_sale_movements,
    'added_sale_quantity_milli': added_sale_qty,
    'stock_adjustment_movements': added_adjustments,
    'stock_adjustment_quantity_milli': adjusted_quantity,
    'restored_inventory_triggers': trigger_restored,
    'foreign_key_violations': len(fk), 'integrity_check': integrity,
    'negative_available_stock_combinations': len(negative),
    'shipment_vs_sale_ledger_mismatches': ledger_mismatch,
    'noncancelled_order_lines_without_reservation': reservation_gaps,
}
con.close()
Path('/mnt/data/QORVEX_Inventory_Completion_Report_v3.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps(summary, indent=2, ensure_ascii=False))
if fk or integrity != 'ok' or not all(trigger_restored.values()) or negative or ledger_mismatch or reservation_gaps:
    raise SystemExit('VALIDATION FAILED; inspect report and do not use output as final.')
