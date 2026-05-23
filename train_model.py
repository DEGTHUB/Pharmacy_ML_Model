

import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
import pandas as pd
import json
from mlxtend.frequent_patterns import apriori, association_rules

def main():
    print("Loading dataset...")
    df = pd.read_csv('pharmacy_mba_with_prices.csv')

    print("Cleaning data...")
    df['Date'] = pd.to_datetime(df['Date'])
    df['Quantity'] = df['Quantity'].fillna(1)
    df['Unit_Price'] = df['Unit_Price'].fillna(df['Unit_Price'].mean())
    df['Total_Price'] = df['Quantity'] * df['Unit_Price']
    df = df.dropna(subset=['Transaction_ID', 'Date', 'Item_Name'])
    df = df.drop_duplicates()

    print("Running Apriori Algorithm (Market Basket Analysis)...")
    basket = (df.groupby(['Transaction_ID', 'Item_Name'])['Quantity']
              .sum().unstack().reset_index().fillna(0)
              .set_index('Transaction_ID'))
    basket_sets = (basket > 0).astype(bool)

    frequent_itemsets = apriori(basket_sets, min_support=0.02, use_colnames=True)
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.2)
    
    rules['antecedent_len'] = rules['antecedents'].apply(lambda x: len(x))
    rules['consequent_len'] = rules['consequents'].apply(lambda x: len(x))
    rules['total_items'] = rules['antecedent_len'] + rules['consequent_len']
    
    complex_rules = rules[rules['total_items'] >= 3]
    complex_rules = complex_rules.sort_values('confidence', ascending=False)
    
    
    complex_rules['antecedents'] = complex_rules['antecedents'].apply(lambda x: ' + '.join(list(x)))
    complex_rules['consequents'] = complex_rules['consequents'].apply(lambda x: ' + '.join(list(x)))

    print("Saving learned rules to pharmacy_rules.csv...")
    complex_rules.to_csv('pharmacy_rules.csv', index=False)
    
  
    print("Calculating top-selling metrics and AOV for the dashboard...")
    
    top_qty = df.groupby('Item_Name')['Quantity'].sum().sort_values(ascending=False).head(10)
    top_rev = df.groupby('Item_Name')['Total_Price'].sum().sort_values(ascending=False).head(10)
    average_spend = df.groupby('Transaction_ID')['Total_Price'].sum().mean()

    dashboard_metrics = {
        "average_revenue_per_order": round(float(average_spend), 2),
        "top_items_by_quantity": [{"item": k, "quantity": int(v)} for k, v in top_qty.items()],
        "top_items_by_revenue": [{"item": k, "revenue": round(float(v), 2)} for k, v in top_rev.items()]
    }

    print("Saving charts data to dashboard_metrics.json...")
    with open('dashboard_metrics.json', 'w') as f:
        json.dump(dashboard_metrics, f)

    print(" Training complete.")

if __name__ == "__main__":
    main()