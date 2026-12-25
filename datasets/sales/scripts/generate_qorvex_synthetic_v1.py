import sqlite3, random, json, shutil, hashlib
from pathlib import Path
from datetime import datetime, timedelta

BASE=Path('/mnt/data/QORVEX_SarayeTel_Physical_v0.4.db')
OUT=Path('/mnt/data/QORVEX_SarayeTel_Synthetic_v1.db')
SEED=20261224
random.seed(SEED)
if OUT.exists(): OUT.unlink()
shutil.copy2(BASE, OUT)
c=sqlite3.connect(OUT)
c.execute('PRAGMA foreign_keys=ON')
c.execute('PRAGMA journal_mode=WAL')
c.row_factory=sqlite3.Row

def ins(table, **kw):
    cols=','.join(kw); qs=','.join('?' for _ in kw)
    cur=c.execute(f'INSERT INTO {table} ({cols}) VALUES ({qs})', tuple(kw.values()))
    return cur.lastrowid

def dt(days_back=0, hour=None):
    d=datetime(2025,1,1)+timedelta(days=random.randint(0, min(days_back, 723)))
    return (d.replace(hour=hour) if hour is not None else d.replace(hour=random.randint(8,21),minute=random.randint(0,59))).isoformat(timespec='seconds')

try:
 c.execute('BEGIN')
 # Master/reference data
 for i in range(1,6): ins('branches',branch_id=i,branch_code=f'BR{i:02}',branch_name=['Tehran Central','Tehran North','Karaj','Isfahan','Shiraz'][i-1],city=['Tehran','Tehran','Karaj','Isfahan','Shiraz'][i-1],region='Iran',country_code='IR',timezone='Asia/Tehran',is_active=1)
 for i in range(1,26):
  ins('employees',employee_id=i,employee_code=f'EMP{i:03}',first_name=f'Employee{i}',last_name=f'Synthetic',email=f'emp{i}@example.invalid',hire_date='2021-01-01',is_active=1)
  ins('employee_branch_assignments',employee_id=i,branch_id=((i-1)%5)+1,role_code='sales' if i<=20 else 'manager',valid_from='2021-01-01',is_primary=1)
 for i in range(1,6): ins('teams',team_id=i,team_code=f'TEAM{i}',team_name=f'Sales Team {i}')
 for i in range(1,26): ins('employee_team_assignments',employee_id=i,team_id=((i-1)%5)+1,role_code='member',valid_from='2021-01-01')
 for i,n in enumerate(['Electronics','Home Appliances','Personal Care','Accessories','Office'],1): ins('product_categories',product_category_id=i,category_code=f'CAT{i}',category_name=n)
 for i,n in enumerate(['Aftab','Dena','Mehr','Nova','Rayan'],1): ins('brands',brand_id=i,brand_name=n)
 for i in range(1,81):
  cat=((i-1)%5)+1; brand=((i-1)%5)+1
  ins('products',product_id=i,sku=f'SKU-{i:04}',barcode=f'626000{i:07}',product_name=f'Synthetic Product {i:03}',product_category_id=cat,brand_id=brand,unit_of_measure='unit',is_active=1)
  cost=random.randint(500_000,8_000_000); price=int(cost*random.uniform(1.18,1.65))
  ins('product_cost_history',product_id=i,currency_code='IRR',costing_method='weighted_average',unit_cost_minor=cost,valid_from='2025-01-01')
  ins('product_price_history',product_id=i,currency_code='IRR',price_type='list',unit_price_minor=price,valid_from='2025-01-01')
 for i in range(1,1001):
  ins('customers',customer_id=i,customer_code=f'CUST{i:05}',first_name=f'Customer{i}',last_name='Synthetic',registration_at=dt(700),customer_status='active',created_at=dt(700))
  ins('customer_addresses',customer_id=i,address_type='billing',address_line=f'Synthetic Street {i}',city=random.choice(['Tehran','Karaj','Isfahan','Shiraz']),postal_code=f'{random.randint(1000000000,9999999999)}',country_code='IR',valid_from='2025-01-01')
  ins('customer_consent_records',customer_id=i,purpose_code='marketing',consent_status=random.choice(['granted','denied']),captured_at=dt(700),source_channel='web',policy_version='1.0')
 for i in range(1,7): ins('warehouses',warehouse_id=i,branch_id=((i-1)%5)+1,warehouse_code=f'WH{i:02}',warehouse_name=f'Warehouse {i}',warehouse_type='branch' if i>1 else 'central')
 for i in range(1,11): ins('suppliers',supplier_id=i,supplier_code=f'SUP{i:03}',supplier_name=f'Synthetic Supplier {i}',supplier_status='active')
 for i in range(1,81):
  ins('supplier_products',supplier_id=((i-1)%10)+1,product_id=i,supplier_sku=f'SUPSKU-{i:04}',lead_time_days=random.randint(2,21),minimum_order_quantity_milli=1000)
 for i in range(1,4): ins('carriers',carrier_id=i,carrier_code=f'CARR{i}',carrier_name=f'Carrier {i}')
 for i,n in enumerate(['Cash','Card','Bank transfer','Online gateway'],1): pass
 for i,(code,name,typ) in enumerate([('1000','Cash','asset'),('1100','Bank','asset'),('1200','Accounts Receivable','asset'),('2000','Accounts Payable','liability'),('3000','Equity','equity'),('4000','Sales Revenue','revenue'),('5000','Cost of Goods Sold','expense'),('6000','Operating Expenses','expense'),('2100','Tax Payable','liability')],1): ins('chart_of_accounts',account_id=i,account_code=code,account_name=name,account_type=typ)
 ins('accounting_periods',accounting_period_id=1,period_name='FY2025-26',starts_on='2025-01-01',ends_on='2026-12-31',period_status='open')
 # Inventory opening balances
 for wh in range(1,7):
  for p in range(1,81): ins('inventory_transactions',warehouse_id=wh,product_id=p,transaction_type='opening',quantity_milli=50000,unit_cost_minor=600000,currency_code='IRR',occurred_at='2025-01-01T00:00:00',source_reference=f'OPEN-{wh}-{p}')
 # Purchase orders and receipts; positive stock receipt movements
 po_id=1; gri_id=1
 for batch in range(1,31):
  sup=((batch-1)%10)+1; wh=((batch-1)%6)+1
  ins('purchase_orders',purchase_order_id=po_id,purchase_order_number=f'PO-{po_id:05}',supplier_id=sup,destination_warehouse_id=wh,currency_code='IRR',ordered_at=dt(650),expected_at='2026-12-31',status='received')
  for j in range(1,4):
   p=((batch*3+j-2)%80)+1; qty=random.randint(100,300)*1000; cost=random.randint(500_000,8_000_000)
   poi=ins('purchase_order_items',purchase_order_id=po_id,line_number=j,product_id=p,quantity_ordered_milli=qty,quantity_received_milli=0,unit_cost_minor=cost)
   gr=ins('goods_receipts',purchase_order_id=po_id,warehouse_id=wh,received_at=dt(640),receipt_status='accepted')
   ins('goods_receipt_items',goods_receipt_id=gr,purchase_order_item_id=poi,quantity_received_milli=qty,quantity_rejected_milli=0)
   ins('inventory_transactions',warehouse_id=wh,product_id=p,transaction_type='purchase_receipt',quantity_milli=qty,unit_cost_minor=cost,currency_code='IRR',occurred_at=dt(640),source_reference=f'GR-{gr}')
  po_id+=1
 # Orders, items, payments, reservations, fulfilment and shipments
 order_id=1; item_id=1; pay_id=1; ptx_id=1; fo_id=1; foi_id=1; ship_id=1; shipitem_id=1; res_id=1
 order_items_by_order={}; payment_by_order={}
 for o in range(1,601):
  cust=random.randint(1,1000); branch=random.randint(1,5); emp=((branch-1)*5)+random.randint(1,5); channel=random.randint(1,4); ordered=dt(700)
  status=random.choices(['fulfilled','placed','cancelled','partially_fulfilled'],[0.78,0.10,0.06,0.06])[0]
  ins('orders',order_id=order_id,order_number=f'ORD-{order_id:07}',customer_id=cust,branch_id=branch,primary_sales_employee_id=emp,sales_channel_id=channel,order_status_code=status,ordered_at=ordered,currency_code='IRR')
  nlines=random.randint(1,4); oitems=[]; total=0
  for ln in range(1,nlines+1):
   p=random.randint(1,80); qty=random.randint(1,4)*1000; cost=random.randint(500_000,8_000_000); price=int(cost*random.uniform(1.2,1.6)); discount=random.choice([0,0,0,int(price*qty/1000*.03)])
   oi=ins('order_items',order_item_id=item_id,order_id=order_id,line_number=ln,product_id=p,quantity_milli=qty,unit_sale_price_minor=price,discount_minor=discount,tax_minor=0,unit_cost_minor_at_sale=cost)
   oitems.append((oi,p,qty,price,cost)); total+=price*(qty//1000)-discount
   if status not in ('cancelled',):
    ins('inventory_reservations',inventory_reservation_id=res_id,warehouse_id=branch+1,product_id=p,order_item_id=oi,quantity_milli=qty,reservation_status='released' if status=='fulfilled' else 'active',reserved_at=ordered)
    res_id+=1
   item_id+=1
  order_items_by_order[order_id]=oitems
  # one or two payments, usually captured; total value split
  n_pay=random.choice([1,1,1,2]); amounts=[total] if n_pay==1 else [total//2,total-total//2]
  pids=[]
  for amt in amounts:
   payment_status='captured' if status!='cancelled' else 'failed'
   pid=ins('payments',payment_id=pay_id,order_id=order_id,payment_method_id=random.randint(1,4),currency_code='IRR',amount_minor=max(1,amt),payment_status=payment_status,created_at=ordered,captured_at=ordered if payment_status=='captured' else None,transaction_reference=f'PAYREF-{pay_id}')
   ins('payment_transactions',payment_transaction_id=ptx_id,payment_id=pid,transaction_type='capture',transaction_status='succeeded' if payment_status=='captured' else 'failed',amount_minor=max(1,amt),occurred_at=ordered,provider_reference=f'PROV-{ptx_id}')
   pids.append(pid); pay_id+=1; ptx_id+=1
  payment_by_order[order_id]=pids
  if status in ('fulfilled','partially_fulfilled'):
   fo=ins('fulfilment_orders',fulfilment_order_id=fo_id,order_id=order_id,fulfilment_number=f'FUL-{fo_id:07}',warehouse_id=branch+1,status='shipped' if status=='fulfilled' else 'allocated',created_at=ordered)
   fo_items=[]
   for oi,p,qty,price,cost in oitems:
    foi=ins('fulfilment_order_items',fulfilment_order_item_id=foi_id,fulfilment_order_id=fo,order_item_id=oi,quantity_milli=qty)
    fo_items.append((foi,p,qty,cost)); foi_id+=1
   if status=='fulfilled':
    sh=ins('shipments',shipment_id=ship_id,fulfilment_order_id=fo,carrier_id=random.randint(1,3),tracking_number=f'TRK-{ship_id:07}',shipment_status='delivered',shipped_at=ordered,delivered_at=ordered)
    for foi,p,qty,cost in fo_items:
     ins('shipment_items',shipment_item_id=shipitem_id,shipment_id=sh,fulfilment_order_item_id=foi,quantity_milli=qty); shipitem_id+=1
     ins('inventory_transactions',warehouse_id=branch+1,product_id=p,transaction_type='sale',quantity_milli=-qty,unit_cost_minor=cost,currency_code='IRR',occurred_at=ordered,source_reference=f'ORD-{order_id}')
    ship_id+=1
   fo_id+=1
  # branch and staff history
  if o%20==0: ins('order_assignment_history',order_id=order_id,previous_branch_id=branch, new_branch_id=branch,previous_employee_id=emp,new_employee_id=emp,changed_at=ordered,changed_by_employee_id=emp,reason='Synthetic assignment audit')
  ins('order_status_history',order_id=order_id,previous_status_code='placed',new_status_code=status,changed_at=ordered,changed_by_employee_id=emp,reason='Synthetic status transition')
  # periodic customer interactions
  if o%3==0: ins('customer_interactions',customer_id=cust,branch_id=branch,employee_id=emp,channel_code=['store','web','phone'][channel%3],interaction_type='purchase_followup',occurred_at=ordered,summary='Synthetic customer interaction',source_reference=f'ORD-{order_id}')
  order_id+=1
 # Product associations, shipment event history and warehouse transfers
 for i in range(1,61):
  p=((i-1)%80)+1; related=(p%80)+1
  ins('product_relationships',product_id=p,related_product_id=related,relationship_type='complementary' if i%2 else 'substitute',valid_from='2025-01-01')
 for shid in range(1,ship_id):
  ins('shipment_events',shipment_id=shid,event_code='picked_up',event_description='Synthetic carrier pickup',occurred_at='2026-12-01T10:00:00')
  ins('shipment_events',shipment_id=shid,event_code='delivered',event_description='Synthetic delivery confirmation',occurred_at='2026-12-03T16:00:00')
 for tid in range(1,16):
  src=((tid-1)%6)+1; dst=(src%6)+1; prod=((tid*7-1)%80)+1; qty=random.randint(5,20)*1000
  tr=ins('stock_transfers',stock_transfer_id=tid,transfer_number=f'TRF-{tid:05}',source_warehouse_id=src,destination_warehouse_id=dst,status='completed',requested_at=dt(500))
  ins('stock_transfer_items',stock_transfer_id=tr,product_id=prod,quantity_milli=qty)
  ins('inventory_transactions',warehouse_id=src,product_id=prod,transaction_type='transfer_out',quantity_milli=-qty,unit_cost_minor=600000,currency_code='IRR',occurred_at=dt(500),source_reference=f'TRF-{tid:05}')
  ins('inventory_transactions',warehouse_id=dst,product_id=prod,transaction_type='transfer_in',quantity_milli=qty,unit_cost_minor=600000,currency_code='IRR',occurred_at=dt(500),source_reference=f'TRF-{tid:05}')
 # Returns and refunds on selected fulfilled orders
 ret_id=1; retitem_id=1; refund_id=1; alloc_id=1
 for oid in range(5,601,17):
  if c.execute('SELECT order_status_code FROM orders WHERE order_id=?',(oid,)).fetchone()[0] != 'fulfilled': continue
  oitems=order_items_by_order[oid]
  if not oitems: continue
  oi,p,qty,price,cost=oitems[0]; retqty=1000 if qty>=1000 else qty
  amount=int(price*(retqty//1000))
  rid=ins('returns',return_id=ret_id,return_number=f'RET-{ret_id:06}',order_id=oid,branch_id=((oid-1)%5)+1,requested_at=dt(300),return_status='approved',reason_code=random.choice(['damaged','changed_mind','wrong_item']))
  ins('return_items',return_item_id=retitem_id,return_id=rid,order_item_id=oi,quantity_milli=retqty,condition_code='opened',disposition_code='restock',refund_amount_minor=amount)
  rf=ins('refunds',refund_id=refund_id,return_id=rid,currency_code='IRR',amount_minor=amount,refund_status='processed',created_at=dt(300),processed_at=dt(299))
  remaining=amount
  for pid in payment_by_order[oid]:
   available=c.execute("SELECT amount_minor FROM payments WHERE payment_id=? AND payment_status='captured'",(pid,)).fetchone()
   if not available or remaining<=0: continue
   allocation=min(remaining,available[0])
   ins('refund_allocations',refund_allocation_id=alloc_id,refund_id=rf,payment_id=pid,amount_minor=allocation)
   alloc_id+=1; remaining-=allocation
  if remaining: raise ValueError(f'Refund not fully allocated for order {oid}: {remaining}')
  ret_id+=1; retitem_id+=1; refund_id+=1
 # Campaigns / customer touchpoints
 for i in range(1,13):
  ins('campaigns',campaign_id=i,campaign_code=f'CAMP{i:03}',campaign_name=f'Synthetic Campaign {i}',start_at='2025-01-01',end_at='2026-12-31',campaign_status='completed')
 for i in range(1,1501):
  cust=random.randint(1,1000); camp=random.randint(1,12); when=dt(700)
  c.execute('INSERT OR IGNORE INTO campaign_audience_members(campaign_id,customer_id,assigned_at) VALUES(?,?,?)',(camp,cust,when))
  ins('campaign_touches',campaign_id=camp,customer_id=cust,channel_code=random.choice(['sms','email','push','in_store']),touched_at=when,response_code=random.choice(['clicked','purchased','ignored','redeemed']))
 # Service, calls, transcripts, knowledge base
 for i in range(1,251):
  cust=random.randint(1,1000); oid=random.randint(1,600); branch=random.randint(1,5); emp=((branch-1)*5)+random.randint(1,5); opened=dt(600)
  resolved=opened if i%5 else None
  sc=ins('service_cases',service_case_id=i,case_number=f'CASE-{i:06}',customer_id=cust,order_id=oid,branch_id=branch,assigned_employee_id=emp,case_type=random.choice(['delivery','product','payment','return','general']),priority_code=random.choice(['low','normal','high']),case_status='resolved' if resolved else 'open',opened_at=opened,resolved_at=resolved)
  ins('service_case_events',service_case_id=sc,event_type='opened',occurred_at=opened,employee_id=emp,notes='Synthetic case opened')
  ins('service_case_messages',service_case_id=sc,sender_type='customer',message_text='Synthetic customer support message',sent_at=opened)
  ins('service_case_messages',service_case_id=sc,sender_type='employee',employee_id=emp,message_text='Synthetic support response',sent_at=opened)
  if i%2==0:
   consent=ins('customer_consent_records',customer_id=cust,purpose_code='call_recording',consent_status='granted',captured_at=opened,source_channel='phone',policy_version='1.0')
   call=ins('calls',call_id=i,customer_id=cust,service_case_id=sc,employee_id=emp,call_direction='inbound',started_at=opened,ended_at=opened,recording_reference=f'synthetic://call/{i}',consent_record_id=consent)
   ins('call_transcripts',call_id=call,transcript_version=1,language_code='fa',transcript_text='متن مکالمه مصنوعی برای آزمون تحلیل تماس و احساسات.',generated_at=opened)
 for i in range(1,11):
  ka=ins('knowledge_articles',knowledge_article_id=i,article_code=f'KB{i:03}',title=f'Synthetic Help Article {i}',article_status='published')
  ins('knowledge_article_versions',knowledge_article_id=ka,version_number=1,content='Synthetic knowledge article content for assistant testing.',valid_from='2025-01-01')
 # Expenses, budgets, accounting journals
 for i in range(1,151): ins('expenses',expense_id=i,expense_number=f'EXP-{i:06}',branch_id=random.randint(1,5),currency_code='IRR',expense_category=random.choice(['rent','payroll','utilities','marketing','logistics']),amount_minor=random.randint(1_000_000,80_000_000),incurred_at=dt(700),description='Synthetic operating expense')
 for i in range(1,4):
  b=ins('budgets',budget_id=i,budget_code=f'BUD{i:03}',budget_name=f'Annual Budget {i}',currency_code='IRR',starts_on='2025-01-01',ends_on='2026-12-31',budget_status='approved')
  for br in range(1,6): ins('budget_lines',budget_id=b,account_id=8,branch_id=br,period_start='2026-01-01',budget_amount_minor=500_000_000)
 # Journal entries balanced per batch
 for i in range(1,101):
  date=dt(700)[:10]
  je=ins('journal_entries',journal_entry_id=i,journal_number=f'JE-{i:06}',accounting_period_id=1,entry_date=date,description='Synthetic balanced journal',posting_status='draft')
  amt=random.randint(1_000_000,100_000_000)
  ins('journal_entry_lines',journal_entry_id=je,line_number=1,account_id=1,currency_code='IRR',debit_minor=amt,credit_minor=0,branch_id=random.randint(1,5))
  ins('journal_entry_lines',journal_entry_id=je,line_number=2,account_id=random.choice([4,6,7,8]),currency_code='IRR',debit_minor=0,credit_minor=amt,branch_id=random.randint(1,5))
  c.execute("UPDATE journal_entries SET posting_status='posted',posted_at=? WHERE journal_entry_id=?",(date,je))
 # Model governance, forecasts and anomalies
 model_specs=[('Demand Forecast','demand_forecasting','forecast'),('Customer Churn','churn_prediction','classification'),('Sales Anomaly','anomaly_detection','anomaly'),('Sentiment Analysis','sentiment','nlp'),('Order Delay','delay_prediction','classification')]
 run_id=1; forecast_id=1; fval_id=1; anomaly_id=1; alert_id=1
 for i,(name,purpose,typ) in enumerate(model_specs,1):
  mid=ins('model_registry',model_id=i,model_name=name,model_purpose=purpose,model_type=typ)
  ver=ins('model_versions',model_version_id=i,model_id=mid,version_number='1.0.0',artifact_uri=f'synthetic://models/{i}',parameters_json='{}',training_dataset_version='synthetic-v1',version_status='validated',created_at='2026-12-01')
  rid=ins('model_execution_runs',model_execution_run_id=run_id,model_version_id=ver,run_type='batch',started_at='2026-12-20T01:00:00',completed_at='2026-12-20T01:05:00',run_status='completed',input_snapshot_reference='synthetic-v1',output_reference=f'synthetic://outputs/{i}',metrics_json=json.dumps({'synthetic':True,'sample_size':600}))
  if typ=='forecast':
   fr=ins('forecast_runs',forecast_run_id=forecast_id,model_execution_run_id=rid,target_type='product',target_reference='SKU-0001',granularity='week',horizon_periods=8,generated_at='2026-12-20T01:05:00')
   for h in range(8):
    pred=random.randint(20,100); ins('forecast_values',forecast_value_id=fval_id,forecast_run_id=fr,period_start=(datetime(2026,12,21)+timedelta(days=7*h)).date().isoformat(),predicted_value=pred,lower_bound=pred*.8,upper_bound=pred*1.2,actual_value=None); fval_id+=1
   forecast_id+=1
  else:
   ar=ins('anomaly_results',anomaly_result_id=anomaly_id,model_execution_run_id=rid,subject_type='order',subject_reference=f'ORD-{random.randint(1,600):07}',anomaly_score=round(random.random(),4),severity_code=random.choice(['low','medium','high']),detected_at='2026-12-20T01:05:00',review_status='unreviewed')
   ins('alerts',alert_id=alert_id,anomaly_result_id=ar,alert_type='model_anomaly',severity_code='medium',alert_status='open',created_at='2026-12-20T01:05:00'); anomaly_id+=1; alert_id+=1
  run_id+=1
 # Bank reconciliation sample
 rr=ins('reconciliation_runs',reconciliation_run_id=1,run_name='Synthetic bank reconciliation',started_at='2026-12-21T00:00:00',completed_at='2026-12-21T00:10:00',run_status='completed')
 bs=ins('bank_statements',bank_statement_id=1,bank_account_reference='SYNTH-BANK-001',statement_start='2026-12-01',statement_end='2026-12-31',currency_code='IRR')
 txrows=c.execute("SELECT payment_transaction_id,provider_reference,amount_minor,occurred_at FROM payment_transactions WHERE transaction_status='succeeded' ORDER BY payment_transaction_id LIMIT 100").fetchall()
 for i,r in enumerate(txrows,1):
  line=ins('bank_statement_lines',bank_statement_id=bs,transaction_reference=r['provider_reference'],transaction_date=r['occurred_at'][:10],amount_minor=r['amount_minor'],description='Synthetic bank credit')
  ins('reconciliation_matches',reconciliation_run_id=rr,bank_statement_line_id=line,payment_transaction_id=r['payment_transaction_id'],match_status='matched',confidence_score=0.99)
 # A small set of explicit bank reconciliation exceptions
 for i in range(1,6):
  line=ins('bank_statement_lines',bank_statement_id=1,transaction_reference=f'UNMATCHED-{i}',transaction_date='2026-12-22',amount_minor=random.randint(100000,5000000),description='Synthetic unmatched bank debit')
  ins('reconciliation_exceptions',reconciliation_run_id=1,bank_statement_line_id=line,exception_type='unmatched_statement_line',description='No corresponding internal payment transaction in the synthetic sample',resolution_status='open')
 # Audit trail samples for important synthetic events
 for i in range(1,51):
  ins('audit_log',entity_type='order',entity_reference=f'ORD-{i:07}',action_code='created',actor_type='employee',employee_id=((i-1)%25)+1,occurred_at='2026-12-20T12:00:00',change_payload_json='{"synthetic":true}')
 # Data quality rule catalogue + result
 for i,(code,entity,definition,sev) in enumerate([
  ('ORDERS_CUSTOMER_FK','orders','Customer reference must resolve where populated','error'),('ORDER_ITEMS_QTY_POS','order_items','Order item quantity must be positive','error'),('PAYMENT_AMOUNT_POS','payments','Payment amount must be positive','error'),('INVENTORY_LEDGER','inventory_transactions','Inventory ledger quantities must reconcile','error')],1):
  q=ins('data_quality_checks',data_quality_check_id=i,check_code=code,entity_name=entity,check_definition=definition,severity=sev,is_active=1)
  ins('data_quality_results',data_quality_check_id=q,checked_at='2026-12-24T00:00:00',records_checked=600,records_failed=0,result_status='passed',details_json='{"synthetic":true}')
 c.commit()
except Exception:
 c.rollback(); raise
# Post-load integrity checks
fk=c.execute('PRAGMA foreign_key_check').fetchall()
integrity=c.execute('PRAGMA integrity_check').fetchone()[0]
counts={t:c.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'") ]}
summary={'seed':SEED,'synthetic_only':True,'orders':counts.get('orders'),'order_items':counts.get('order_items'),'customers':counts.get('customers'),'products':counts.get('products'),'branches':counts.get('branches'),'inventory_transactions':counts.get('inventory_transactions'),'service_cases':counts.get('service_cases'),'calls':counts.get('calls'),'campaign_touches':counts.get('campaign_touches'),'foreign_key_violations':len(fk),'integrity_check':integrity,'table_counts':counts}
c.close()
Path('/mnt/data/QORVEX_Synthetic_Data_Report_v1.md').write_text('# QORVEX SarayeTel — Synthetic Dataset v1\n\n- Random seed: `20261224`\n- Dataset: entirely synthetic; not actual SarayeTel business data.\n- Database: `QORVEX_SarayeTel_Synthetic_v1.db`\n- Integrity check: `'+integrity+'`\n- Foreign-key violations: `'+str(len(fk))+'`\n\n## Key record counts\n\n'+ '\n'.join(f'- {k}: {v}' for k,v in summary.items() if k not in ('table_counts','seed','synthetic_only'))+'\n\n## Full table counts\n\n'+'\n'.join(f'- `{k}`: {v}' for k,v in counts.items())+'\n',encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
if fk or integrity!='ok': raise SystemExit('Integrity validation failed')
