import warnings, sys, os
warnings.filterwarnings("ignore")

# Force UTF-8 output so box-drawing chars render correctly on Windows
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ── ANSI colour codes ─────────────────────────────────────────────────────────
RESET  = "\033[0m"
BOLD   = "\033[1m"
CYAN   = "\033[96m"
VIOLET = "\033[95m"
GREEN  = "\033[92m"
AMBER  = "\033[93m"
RED    = "\033[91m"
WHITE  = "\033[97m"
DIM    = "\033[2m"


def divider():
    print(f"{DIM}{'='*54}{RESET}")

# =============================================================================
# 1. TRAIN THE MODEL
# =============================================================================
def train_model():
    print(f"{DIM}[*] Loading dataset and training model ...{RESET}", end="", flush=True)

    # Locate train.csv next to this script
    base = os.path.dirname(os.path.abspath(__file__))
    df   = pd.read_csv(os.path.join(base, "train.csv"))

    features = ["GrLivArea", "BedroomAbvGr", "FullBath"]
    target   = "SalePrice"

    data = df[features + [target]].dropna()
    X = data[features].values
    y = data[target].values

    model = LinearRegression()
    model.fit(X, y)

    y_pred = model.predict(X)
    r2   = r2_score(y, y_pred)
    mae  = mean_absolute_error(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))

    print(f"\r{GREEN}[OK] Model trained successfully!{RESET}          ")
    print(f"     {DIM}R2 Score : {r2:.4f}  |  MAE : ${mae:,.0f}  |  RMSE : ${rmse:,.0f}{RESET}")
    divider()
    return model

# =============================================================================
# 2. VALIDATED INPUT HELPERS
# =============================================================================
def get_float(prompt, min_val=0, max_val=None):
    while True:
        try:
            val = float(input(prompt).strip())
            if val < min_val:
                print(f"  {RED}Value must be >= {min_val}. Try again.{RESET}")
                continue
            if max_val is not None and val > max_val:
                print(f"  {RED}Value must be <= {max_val}. Try again.{RESET}")
                continue
            return val
        except ValueError:
            print(f"  {RED}Invalid input. Please enter a number.{RESET}")

def get_int(prompt, min_val=0, max_val=None):
    while True:
        try:
            val = int(input(prompt).strip())
            if val < min_val:
                print(f"  {RED}Value must be >= {min_val}. Try again.{RESET}")
                continue
            if max_val is not None and val > max_val:
                print(f"  {RED}Value must be <= {max_val}. Try again.{RESET}")
                continue
            return val
        except ValueError:
            print(f"  {RED}Invalid input. Please enter a whole number.{RESET}")

# =============================================================================
# 3. PRICE TIER
# =============================================================================
def price_tier(price):
    if   price < 100_000: return f"{CYAN}Budget Home{RESET}"
    elif price < 200_000: return f"{GREEN}Mid-Range Home{RESET}"
    elif price < 350_000: return f"{AMBER}Premium Home{RESET}"
    else:                 return f"{VIOLET}Luxury Home{RESET}"

# =============================================================================
# 4. MAIN LOOP
# =============================================================================
def main():
    model = train_model()

    while True:
        print(f"\n{CYAN}{BOLD}  Enter house details to get a price estimate:{RESET}")
        print()

        sq_ft     = get_float(f"  {WHITE}[1] Square Footage     (e.g. 1500) : {RESET}", min_val=100, max_val=15000)
        bedrooms  = get_int  (f"  {WHITE}[2] Number of Bedrooms (e.g. 3)    : {RESET}", min_val=0,   max_val=20)
        bathrooms = get_int  (f"  {WHITE}[3] Number of Bathrooms (e.g. 2)   : {RESET}", min_val=0,   max_val=10)

        X_input   = np.array([[sq_ft, bedrooms, bathrooms]])
        predicted = max(0, model.predict(X_input)[0])
        tier      = price_tier(predicted)

        b, c = model.intercept_, model.coef_

        print()
        divider()
        print(f"\n  {BOLD}{GREEN}  Estimated House Price{RESET}")
        print(f"\n      {AMBER}{BOLD}$  {predicted:>12,.2f}{RESET}")
        print(f"\n      Category  :  {tier}")
        print(f"      Input     :  {sq_ft:,.0f} sq ft  |  {bedrooms} bed  |  {bathrooms} bath")

        print(f"\n  {DIM}--- Price Breakdown ---")
        print(f"  Base value                  :  ${b:>10,.2f}")
        print(f"  + {sq_ft:>6,.0f} sqft x ${c[0]:7.2f}  :  ${c[0]*sq_ft:>10,.2f}")
        print(f"  + {bedrooms:>6d} bed   x ${c[1]:7.2f}  :  ${c[1]*bedrooms:>10,.2f}")
        print(f"  + {bathrooms:>6d} bath  x ${c[2]:7.2f}  :  ${c[2]*bathrooms:>10,.2f}")
        print(f"  {'─'*44}")
        print(f"  Predicted Price             :  ${predicted:>10,.2f}{RESET}")
        divider()

        again = input(f"\n  {CYAN}Predict another house? (y / n) : {RESET}").strip().lower()
        if again not in ("y", "yes"):
            print(f"\n{VIOLET}{BOLD}  Thank you! Goodbye!{RESET}\n")
            break

if __name__ == "__main__":
    main()
