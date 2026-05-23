
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import pandas as pd
import json
import random
from datetime import datetime
import uvicorn


app = FastAPI(title="Pharmacy AI Backend", description="Checkout & Market Basket API")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


try:
    rules_df = pd.read_csv('pharmacy_rules.csv')
    print("AI Rules loaded successfully.")


except FileNotFoundError:
    print("arning: pharmacy_rules.csv not found. Run train_model.py first!")
    rules_df = pd.DataFrame()


class CartItem(BaseModel):
    item_name: str
    price: float
    quantity: int

class CheckoutSession(BaseModel):
    customer_id: str
    cart: List[CartItem]

class PaymentRequest(BaseModel):
    customer_id: str
    amount_due: float
    payment_method: str

order_database = []


#--------------------------------------------------------------------------------
@app.post("/api/checkout")
def initialize_checkout(session: CheckoutSession):
    """Handles the Checkout block and triggers the MBA Upsell."""
    total_amount = sum(item.price * item.quantity for item in session.cart)
    cart_item_names = set([item.item_name for item in session.cart])
    
    
    recommendations = []
    if not rules_df.empty:
        for index, row in rules_df.iterrows():
            # Check if the customer's cart contains the "If" part of our rule
            rule_items = set([item.strip() for item in row['antecedents'].split('+')])
            if rule_items.issubset(cart_item_names):
                recommendations.append({
                    "upsell_item": row['consequents'],
                    "confidence": round(row['confidence'] * 100, 1)
                })
        # Sort to give the best recommendation first
        recommendations = sorted(recommendations, key=lambda x: x['confidence'], reverse=True)[:2]

    return {
        "status": "Checkout Ready",
        "total_due": round(total_amount, 2),
        "cart_summary": list(cart_item_names),
        "ai_upsell_recommendations": recommendations,
        "message": "Display upsells to customer, then send to Payment Gateway."
    }

#------------------------------------------------------------------------
@app.post("/api/process_payment")
def process_payment(request: PaymentRequest):
    """Handles the Payment Gateway block."""
    payment_successful = True
    if payment_successful:
        transaction_id = f"TXN-{random.randint(100000, 999999)}"
        return {
            "status": "success",
            "transaction_id": transaction_id,
            "message": "Payment cleared. Proceed to create order."
        }
    else:
        return {"status": "failed", "message": "Card declined."}

@app.post("/api/create_order")
def create_order(customer_id: str, transaction_id: str, cart: List[CartItem]):
    """Handles the Order History block."""
    new_order = {
        "order_id": f"ORD-{random.randint(1000, 9999)}",
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "customer_id": customer_id,
        "transaction_id": transaction_id,
        "items_purchased": [{"item": i.item_name, "qty": i.quantity} for i in cart],
        "status": "Completed"
    }
    order_database.append(new_order)
    return {
        "status": "Order Successfully Created",
        "order_details": new_order
    }

#-------------------------------------------------------------------------------------
@app.get("/api/order_history")
def get_history():
    """Returns the mock database history."""
    return {"total_orders": len(order_database), "history": order_database}


#---------------------------------------------------------------------------------------
@app.get("/api/business_insights")
def get_business_insights():
    """Route for the Admin Dashboard to view Market Basket Rules AND Chart Metrics."""
    
    
    insights = []
    if not rules_df.empty:
        sorted_rules = rules_df.sort_values(by="lift", ascending=False)
        for index, row in sorted_rules.iterrows():
            insights.append({
                "if_customer_buys": row['antecedents'],
                "recommend_item": row['consequents'],
                "support_percent": round(row['support'] * 100, 1),
                "confidence_percent": round(row['confidence'] * 100, 1),
                "lift_score": round(row['lift'], 2)
            })

    
    chart_data = {}
    try:
        with open('dashboard_metrics.json', 'r') as f:
            chart_data = json.load(f)
    except FileNotFoundError:
        print(" Warning: dashboard_metrics.json not found.")

  
    return {
        "status": "success",
        "total_insights_found": len(insights),
        "ai_rules": insights,
        "charts": chart_data 
    }


if __name__ == "__main__":
    # Run the API on localhost port 8000
    uvicorn.run(app, host="127.0.0.1", port=8000)