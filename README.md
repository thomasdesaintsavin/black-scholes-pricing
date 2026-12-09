# Black-Scholes Pricing

Implémentation en Python du modèle de Black-Scholes, avec calcul des Greeks, simulation Monte Carlo, volatilité implicite et une application Streamlit interactive.

## Fonctionnalités

- Prix des calls et des puts européens (formule fermée)
- Greeks : Delta, Gamma, Vega, Theta, Rho
- Simulation Monte Carlo et comparaison avec la formule fermée
- Volatilité implicite (Newton-Raphson)
- Visualisations : prix en fonction de la volatilité, comparaison Black-Scholes et Monte Carlo
- Smile de volatilité à partir des données réelles de Yahoo Finance

## Installation

```bash
git clone https://github.com/thomasdesaintsavin/black-scholes-pricing.git
cd black-scholes-pricing
pip install -r requirements.txt
```

## Formule

```
C  = S0 · Φ(d1) − K · exp(−rT) · Φ(d2)
d1 = [ln(S0/K) + (r + σ²/2) T] / (σ √T)
d2 = d1 − σ √T
```

## Utilisation

```bash
python3 black_scholes.py
```

Exemple de sortie :

```
Call = 10.45
Put  = 5.57
Monte Carlo = 10.46 | Black-Scholes = 10.45
Vol implicite ≈ 0.2000
```

Visualisations :

- `visualisation.py` : prix du call en fonction de la volatilité
- `compare_mc_bs.py` : comparaison Monte Carlo et Black-Scholes

## Tests unitaires

Les tests (`pytest`) vérifient :

- la **parité put-call** : C − P ≈ S − K·exp(−rT)
- la **cohérence Monte Carlo et Black-Scholes** : écart inférieur à 2 %
- la **volatilité implicite** : on retrouve σ à partir d'un prix donné
- la **cohérence des Greeks** : signes et plages de valeurs attendus

```bash
pytest -q
```

Sortie typique : `4 passed in 0.37s`.

## Application Streamlit

```bash
streamlit run app.py
```

**Onglet 1 : Black-Scholes et Greeks**

- Saisie des paramètres (S, K, T, r, σ)
- Prix du call, du put et Greeks
- Courbes interactives (prix, delta, etc.)

**Onglet 2 : Smile de volatilité (Yahoo Finance)**

- Récupération du prix spot et des chaînes d'options (calls et puts) pour plusieurs échéances
- Volatilité implicite par inversion de Black-Scholes (méthode de Brent)
- Smile de volatilité en fonction du strike
- Filtres de liquidité : volume minimal et écart bid-ask
- Résultats sous forme de tableau et de graphique interactif

## Structure

```
black-scholes-pricing/
├── black_scholes.py     # pricing, Greeks, Monte Carlo, volatilité implicite
├── visualisation.py     # prix du call en fonction de σ
├── compare_mc_bs.py     # Monte Carlo et formule fermée
├── yahoo_iv_smile.py    # smile de volatilité sur données Yahoo Finance
├── app.py               # application Streamlit
├── test_pricing.py      # tests unitaires
├── requirements.txt
└── LICENSE
```

## Licence

MIT, voir [LICENSE](LICENSE).
