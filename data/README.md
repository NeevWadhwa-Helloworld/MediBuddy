# Local data setup

Place the supplied spreadsheets in `data/raw/` using these names:

- `insurance_prices.xlsx` — policy number, age, sex, BMI, and charges in INR
- `personal_details.xlsx` — policy number, children, smoker status, and region

The source files are intentionally excluded from version control. Do not commit
policy-level or health-related records to a public repository unless you have
explicit permission. The analysis joins the files on `Policy no.`; it does not
concatenate them or join on charges.
