
import sqlite3
import numpy as np
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DB_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "sales"
    / "sarayetel.db"
)

rng = np.random.default_rng(42)


def main():

    with sqlite3.connect(DB_PATH) as conn:

        cursor = conn.cursor()

        cursor.execute("PRAGMA foreign_keys = ON")

        # Create tables if they do not exist
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS branches (
                branch_id INTEGER PRIMARY KEY,
                branch_name TEXT NOT NULL,
                city TEXT NOT NULL
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sales_staff (
                staff_id INTEGER PRIMARY KEY,
                staff_name TEXT NOT NULL,
                branch_id INTEGER NOT NULL,
                FOREIGN KEY (branch_id)
                    REFERENCES branches(branch_id)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS order_assignments (
                order_id INTEGER PRIMARY KEY,
                branch_id INTEGER NOT NULL,
                staff_id INTEGER NOT NULL,
                FOREIGN KEY (order_id)
                    REFERENCES orders(order_id),
                FOREIGN KEY (branch_id)
                    REFERENCES branches(branch_id),
                FOREIGN KEY (staff_id)
                    REFERENCES sales_staff(staff_id)
            )
        """)

        # Remove previous synthetic assignments and staff
        cursor.execute("DELETE FROM order_assignments")
        cursor.execute("DELETE FROM sales_staff")
        cursor.execute("DELETE FROM branches")

        # Create five branches in five cities
        branches = [
            (1, "Tehran Branch", "Tehran"),
            (2, "Qom Branch", "Qom"),
            (3, "Isfahan Branch", "Isfahan"),
            (4, "Mashhad Branch", "Mashhad"),
            (5, "Kashan Branch", "Kashan")
        ]

        cursor.executemany("""
            INSERT INTO branches
            (branch_id, branch_name, city)
            VALUES (?, ?, ?)
        """, branches)

        # Create five sales staff per branch
        staff_records = []
        staff_id = 1

        for branch_id, branch_name, city in branches:

            for number in range(1, 6):

                staff_records.append((
                    staff_id,
                    f"Staff {staff_id:02d}",
                    branch_id
                ))

                staff_id += 1

        cursor.executemany("""
            INSERT INTO sales_staff
            (staff_id, staff_name, branch_id)
            VALUES (?, ?, ?)
        """, staff_records)

        # Retrieve all orders
        cursor.execute("""
            SELECT order_id
            FROM orders
            ORDER BY order_id
        """)

        order_ids = [
            row[0] for row in cursor.fetchall()
        ]

        # Synthetic branch distribution assumptions
        branch_probabilities = [
            0.30,  # Tehran
            0.25,  # Qom
            0.20,  # Isfahan
            0.15,  # Mashhad
            0.10   # Kashan
        ]

        assignments = []

        staff_by_branch = {
            branch_id: [
                staff_id
                for staff_id, _, assigned_branch
                in staff_records
                if assigned_branch == branch_id
            ]
            for branch_id, _, _ in branches
        }

        for order_id in order_ids:

            branch_id = int(
                rng.choice(
                    [1, 2, 3, 4, 5],
                    p=branch_probabilities
                )
            )

            staff_id = int(
                rng.choice(staff_by_branch[branch_id])
            )

            assignments.append((
                order_id,
                branch_id,
                staff_id
            ))

        cursor.executemany("""
            INSERT INTO order_assignments
            (order_id, branch_id, staff_id)
            VALUES (?, ?, ?)
        """, assignments)

        conn.commit()

        # Verify results
        cursor.execute("""
            SELECT
                b.branch_name,
                b.city,
                COUNT(oa.order_id) AS assigned_orders
            FROM branches b
            LEFT JOIN order_assignments oa
                ON b.branch_id = oa.branch_id
            GROUP BY b.branch_id, b.branch_name, b.city
            ORDER BY b.branch_id
        """)

        print("\nBRANCH ASSIGNMENT SUMMARY")
        print("=" * 60)

        for row in cursor.fetchall():
            print(
                f"{row[0]:<20} | {row[1]:<12} | Orders: {row[2]:,}"
            )

        cursor.execute("SELECT COUNT(*) FROM sales_staff")
        total_staff = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM order_assignments")
        total_assignments = cursor.fetchone()[0]

        print("\nDATA GENERATION SUMMARY")
        print("=" * 60)
        print(f"Branches: {len(branches)}")
        print(f"Sales staff: {total_staff}")
        print(f"Total orders assigned: {total_assignments}")


if __name__ == "__main__":
    main()
