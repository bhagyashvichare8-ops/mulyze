# Mulyze: mule account detection

*Live demo:* https://mulyze-bhagyash.streamlit.app/

Ranks bank accounts that may be money mules, explains each alert
and shows where the money went.

## Data
IBM synthetic AML transactions (HI-Small, about 5 million rows).
A "mule" here is an account that both sent and received laundering
transactions. This is my definition, not an IBM label.

## Method
- Trained on 1–5 September 2022, tested on 6–10 September
- Compares only accounts that both sent and received money
- Behaviour, payment type and neighbour features
- Histogram gradient boosting (scikit-learn)

## Results
| Method | PR-AUC | Mules in top 100 |
|---|---|---|
| Model | 0.446 | 83 |
| Senders rule | 0.008 | 0 |
| ACH rule | 0.022 | 0 |
| Model without payment type | 0.170 | 55 |
| Model on LI-Small (unseen) | 0.262 | 41 |

## Limitations
- Synthetic data: most laundering payments use ACH
- Features were chosen using the test days, so scores may be optimistic
- Dollar-amount features ignore other currencies
- Not tested on real bank data

## Run it
Put HI-Small_Trans.csv in data/, then from the project folder:

    pip install streamlit pandas scikit-learn
    python src/train.py
    python src/reasons.py
    python src/trail.py
    streamlit run app.py
