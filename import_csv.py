import pandas as pd
import sqlite3

# Load CSV
df = pd.read_csv("Personal_Finance_Dataset.csv")

# Connect DB
conn = sqlite3.connect("expenseai.db")
c = conn.cursor()

user_id = 1  # IMPORTANT: same user you login with

# Check column names
print(df.columns)

# Loop through CSV and insert
for _, row in df.iterrows():
    try:
        amount = float(row['amount'])   # adjust column name if needed
        category = str(row['category'])
        date = str(row['date'])
        note = str(row.get('note', 'csv data'))

        c.execute("""
            INSERT INTO expenses(user_id, amount, category, date, note)
            VALUES (?, ?, ?, ?, ?)
        """, (user_id, amount, category, date, note))

    except Exception as e:
        print("Skipping row:", e)

conn.commit()
conn.close()

print("✅ CSV data imported successfully!")