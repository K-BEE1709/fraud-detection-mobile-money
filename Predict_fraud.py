# -*- coding: utf-8 -*-
"""
Standalone Fraud Detection Prediction Script
with Ghana Cedis (GHS) support
"""

import pandas as pd1
import numpy as np
import joblib
import os
import locale
from datetime import datetime

# Try to set locale for Ghana Cedis formatting (may not work on all systems)
try:
    locale.setlocale(locale.LC_ALL, 'en_GH.UTF-8')  # Linux/Mac
except:
    try:
        locale.setlocale(locale.LC_ALL, 'english_gh')  # Windows
    except:
        pass  # Fall back to default formatting

# ------------------------------
# 1. Load the trained model pipeline
# ------------------------------
MODEL_FILE = 'fraud_model_pipeline.pkl'

# Ghana Cedis symbol
GHS = "₵"  # or use "GH¢" if you prefer


def format_ghs(amount):
    """Format amount in Ghana Cedis"""
    try:
        # Try locale formatting first
        return f"{GHS} {locale.currency(amount, symbol=False, grouping=True)}"
    except:
        # Fallback formatting
        return f"{GHS} {amount:,.2f}"


# Check if model exists
if not os.path.exists(MODEL_FILE):
    print(f"❌ Error: Model file '{MODEL_FILE}' not found!")
    print("Please train the model first using fraud_model.py")
    exit(1)

# Load the pipeline
print("🔄 Loading trained model...")
pipeline = joblib.load(MODEL_FILE)
print("✅ Model loaded successfully!")


# ------------------------------
# 2. Define prediction function
# ------------------------------
def predict_transaction(transaction_type, amount, step, verbose=True):
    """
    Predict whether a single transaction is fraudulent.

    Parameters:
    transaction_type: str - one of 'PAYMENT', 'TRANSFER', 'CASH_OUT', 'CASH_IN', 'DEBIT'
    amount: float - transaction amount in Ghana Cedis (GHS)
    step: int - time step (1-744, where 1 step = 1 hour)
    verbose: bool - whether to print detailed output

    Returns:
    dict: Dictionary containing prediction results
    """

    # Create a DataFrame with the transaction
    new = pd1.DataFrame({
        'type': [transaction_type],
        'amount': [amount],
        'step': [step]
    })

    # Apply the same feature engineering as during training
    new['log_amount'] = np.log1p(new['amount'])
    new['hour'] = new['step'] % 24
    new['day_of_week'] = (new['step'] // 24) % 7
    new['weekend'] = new['day_of_week'].isin([5, 6]).astype(int)

    # Keep only the features the model expects
    X_new = new[['type', 'log_amount', 'hour', 'day_of_week', 'weekend']]

    # Predict
    pred = pipeline.predict(X_new)[0]
    proba = pipeline.predict_proba(X_new)[0]

    # proba[0] = probability of NOT fraud, proba[1] = probability of FRAUD
    fraud_probability = proba[1]
    legit_probability = proba[0]

    # Determine result
    is_fraud = bool(pred == 1)

    # Get day name
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    day_name = days[int(new['day_of_week'].iloc[0])]

    # Create result dictionary
    result = {
        'is_fraud': is_fraud,
        'fraud_probability': float(fraud_probability),
        'legit_probability': float(legit_probability),
        'transaction_type': transaction_type,
        'amount': amount,
        'formatted_amount': format_ghs(amount),
        'step': step,
        'hour': int(new['hour'].iloc[0]),
        'day_of_week': int(new['day_of_week'].iloc[0]),
        'day_name': day_name,
        'is_weekend': bool(new['weekend'].iloc[0] == 1)
    }

    # Print results if verbose
    if verbose:
        print("\n" + "=" * 60)
        print("📊 FRAUD DETECTION RESULT")
        print("=" * 60)
        print(f"Transaction: {transaction_type}")
        print(f"Amount: {result['formatted_amount']}")
        print(f"Time: Step {step} (Hour {result['hour']}, {day_name})")
        print(f"{'🏖️ WEEKEND' if result['is_weekend'] else '💼 WEEKDAY'}")
        print("-" * 60)

        if is_fraud:
            print("🔴 VERDICT: FRAUDULENT TRANSACTION DETECTED")
            print("⚠️  This transaction shows patterns consistent with fraud!")
        else:
            print("🟢 VERDICT: LEGITIMATE TRANSACTION")
            print("✅ This transaction appears to be normal.")

        print(f"\nFraud Probability: {fraud_probability:.2%}")
        print(f"Confidence Level: {max(fraud_probability, legit_probability):.2%}")

        # Add risk level
        if fraud_probability < 0.2:
            risk = "LOW 🟢"
        elif fraud_probability < 0.5:
            risk = "MEDIUM 🟡"
        elif fraud_probability < 0.8:
            risk = "HIGH 🟠"
        else:
            risk = "VERY HIGH 🔴"

        print(f"Risk Level: {risk}")
        print("=" * 60)

    return result


# ------------------------------
# 3. Interactive mode with Ghana context
# ------------------------------
def interactive_mode():
    """Run interactive prediction mode with Ghana context"""
    print("\n" + "=" * 60)
    print("🇬🇭 GHANA MOBILE MONEY FRAUD DETECTOR")
    print("=" * 60)
    print("Enter transaction details to check for fraud")
    print(f"(Amounts in Ghana Cedis {GHS})")
    print("(Type 'quit' to exit)")

    # Common MoMo transaction examples in Ghana
    print("\n📱 Common Mobile Money Transactions in Ghana:")
    print(f"  • Send money (TRANSFER): {GHS}20 - {GHS}5,000")
    print(f"  • Withdraw (CASH_OUT): {GHS}10 - {GHS}2,000")
    print(f"  • Buy airtime (PAYMENT): {GHS}1 - {GHS}500")
    print(f"  • Deposit (CASH_IN): {GHS}10 - {GHS}10,000")
    print(f"  • Pay bills (DEBIT): {GHS}5 - {GHS}1,000")

    while True:
        print("\n" + "-" * 40)

        # Get transaction type
        print("\nTransaction types:")
        print("  1. PAYMENT   (Buying goods/airtime)")
        print("  2. TRANSFER  (Sending money)")
        print("  3. CASH_OUT  (Withdrawing cash)")
        print("  4. CASH_IN   (Depositing money)")
        print("  5. DEBIT     (Bill payments)")

        type_choice = input("Select type (1-5): ").strip()

        type_map = {
            '1': 'PAYMENT',
            '2': 'TRANSFER',
            '3': 'CASH_OUT',
            '4': 'CASH_IN',
            '5': 'DEBIT'
        }

        if type_choice.lower() == 'quit':
            break

        if type_choice not in type_map:
            print("❌ Invalid choice! Please select 1-5")
            continue

        t_type = type_map[type_choice]

        # Get amount
        try:
            amount_input = input(f"Enter amount in Cedis (e.g., 50, 100.50): {GHS}").strip()
            amount = float(amount_input.replace(',', ''))
            if amount <= 0:
                print("❌ Amount must be positive!")
                continue
            if amount > 1000000:
                print("⚠️  Warning: Amount exceeds ₵1 million! This is unusual.")
        except ValueError:
            print("❌ Invalid amount! Please enter a number.")
            continue

        # Get step (hour)
        print("\n⏰ Time of transaction:")
        print("  1. Early morning (12 AM - 4 AM)")
        print("  2. Morning (5 AM - 11 AM)")
        print("  3. Afternoon (12 PM - 4 PM)")
        print("  4. Evening (5 PM - 8 PM)")
        print("  5. Night (9 PM - 11 PM)")

        time_choice = input("Select time period (1-5): ").strip()

        time_map = {
            '1': 3,  # 3 AM
            '2': 9,  # 9 AM
            '3': 14,  # 2 PM
            '4': 19,  # 7 PM
            '5': 22  # 10 PM
        }

        if time_choice not in time_map:
            print("❌ Invalid choice! Using default (afternoon)")
            hour = 14
        else:
            hour = time_map[time_choice]

        # Get day
        print("\n📅 Day of week:")
        print("  1. Monday - Friday (Weekday)")
        print("  2. Saturday - Sunday (Weekend)")

        day_choice = input("Select (1-2): ").strip()

        # Convert to step (approximate)
        # Assuming day 0 = Monday, step 1 = Monday 12 AM
        day_map = {
            '1': 2,  # Tuesday (random weekday)
            '2': 6  # Saturday
        }

        if day_choice == '1':
            base_day = 2  # Tuesday
        else:
            base_day = 6  # Saturday

        # Calculate step: (day * 24) + hour
        step = (base_day * 24) + hour

        # Make prediction
        predict_transaction(t_type, amount, step)


# ------------------------------
# 4. Batch testing with Ghana examples
# ------------------------------
def batch_test_mode():
    """Test common Ghana mobile money scenarios"""

    test_cases = [
        # Suspicious cases
        ('TRANSFER', 500000, 100, "⚠️  Large transfer at 4 AM - SUSPICIOUS"),
        ('TRANSFER', 850000, 3, "⚠️  Very large transfer at 3 AM - HIGHLY SUSPICIOUS"),
        ('CASH_OUT', 200000, 2, "⚠️  Large cash-out at 2 AM - SUSPICIOUS"),

        # Normal cases
        ('PAYMENT', 50, 350, "✅ Buying airtime at 2 PM - NORMAL"),
        ('TRANSFER', 200, 14, "✅ Sending ₵200 to family at 2 PM - NORMAL"),
        ('CASH_OUT', 100, 10, "✅ Withdrawing ₵100 at 10 AM - NORMAL"),
        ('CASH_IN', 500, 45, "✅ Depositing ₵500 at 9 PM - NORMAL"),

        # Borderline cases
        ('TRANSFER', 10000, 4, "⚠️  ₵10,000 transfer at 4 AM - CHECK"),
        ('CASH_OUT', 5000, 23, "⚠️  ₵5,000 cash-out at 11 PM - CHECK"),
        ('TRANSFER', 2000, 2, "✅ Small transfer at 2 AM - Unusual but may be legit"),

        # Common fraud patterns
        ('TRANSFER', 750000, 2, "🔴 Typical fraud pattern: large night transfer"),
        ('CASH_OUT', 600000, 3, "🔴 Followed by large early morning cash-out"),
    ]

    print("\n" + "=" * 70)
    print("🇬🇭 GHANA MOBILE MONEY SCENARIOS TEST")
    print("=" * 70)

    results = []
    for t_type, amt, st, desc in test_cases:
        result = predict_transaction(t_type, amt, st, verbose=False)
        results.append({
            'type': t_type,
            'amount': amt,
            'formatted': format_ghs(amt),
            'step': st,
            'hour': result['hour'],
            'day': result['day_name'][:3],
            'description': desc,
            'prediction': '🔴 FRAUD' if result['is_fraud'] else '🟢 LEGIT',
            'probability': f"{result['fraud_probability']:.1%}"
        })

    # Print as table
    print(f"\n{'Type':10} {'Amount':12} {'Time':10} {'Prediction':12} {'Prob':8} Description")
    print("-" * 90)
    for r in results:
        time_str = f"{r['hour']:02d}:00 {r['day']}"
        print(
            f"{r['type']:10} {r['formatted']:12} {time_str:10} {r['prediction']:12} {r['probability']:8} {r['description']}")


# ------------------------------
# 5. Quick prediction with GHS
# ------------------------------
def quick_predict(type, amount, step):
    """Quick prediction from command line arguments"""
    result = predict_transaction(type, amount, step)

    # Add summary for quick reference
    print(f"\n📱 Transaction: {type} of {format_ghs(amount)}")
    return result


# ------------------------------
# 6. Main execution
# ------------------------------
if __name__ == "__main__":
    import sys

    print("\n" + "=" * 60)
    print("🇬🇭 GHANA MOBILE MONEY FRAUD DETECTION SYSTEM")
    print("=" * 60)
    print(f"Model: Decision Tree Classifier")
    print(f"Currency: Ghana Cedis ({GHS})")
    print(f"Time: 1 step = 1 hour (steps 1-744)")
    print("=" * 60)

    # Check command line arguments
    if len(sys.argv) == 4:
        # Usage: python predict_fraud_gh.py TRANSFER 500000 100
        t_type = sys.argv[1].upper()
        try:
            amount = float(sys.argv[2])
            step = int(sys.argv[3])
            quick_predict(t_type, amount, step)
        except ValueError:
            print("❌ Invalid arguments. Usage: python predict_fraud_gh.py <type> <amount> <step>")
            print("   Example: python predict_fraud_gh.py TRANSFER 500 100")
    elif len(sys.argv) > 1:
        print("❌ Invalid number of arguments.")
        print("   Usage: python predict_fraud_gh.py <type> <amount> <step>")
        print("   Or run with no arguments for interactive mode.")
    else:
        # No arguments - show menu
        print("\nSelect mode:")
        print("1. Interactive mode (enter Ghana transactions)")
        print("2. Test Ghana scenarios (predefined examples)")
        print("3. Quick single prediction")

        choice = input("\nEnter choice (1/2/3): ").strip()

        if choice == '1':
            interactive_mode()
        elif choice == '2':
            batch_test_mode()
        elif choice == '3':
            print("\n" + "-" * 40)
            print("Enter transaction details:")

            # Type selection
            print("\nTypes: PAYMENT, TRANSFER, CASH_OUT, CASH_IN, DEBIT")
            t_type = input("Type: ").strip().upper()

            if t_type not in ['PAYMENT', 'TRANSFER', 'CASH_OUT', 'CASH_IN', 'DEBIT']:
                print("❌ Invalid type!")
                exit()

            try:
                amount = float(input(f"Amount ({GHS}): ").strip())
                step = int(input("Step (1-744): ").strip())
                quick_predict(t_type, amount, step)
            except ValueError:
                print("❌ Invalid input!")
        else:
            print("❌ Invalid choice. Running interactive mode.")
            interactive_mode()