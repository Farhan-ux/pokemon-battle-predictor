# 🎮 Pokemon Stats Analysis & Battle Predictor ⚔️

> **Gotta Analyze 'Em All!** A fun data science project analyzing 800+ Pokemon across 8 generations with battle prediction ML! 🔥💧🌿⚡

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python)
![Pandas](https://img.shields.io/badge/Pandas-Data-Wrangling-yellow?style=for-the-badge)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-Orange?style=for-the-badge)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualizations-pink?style=for-the-badge)

---

## 📋 What's Inside

| Feature | Description |
|---------|-------------|
| 🧬 **800+ Pokemon** | Procedurally generated across 8 generations with power creep |
| 📊 **12 Visualizations** | Fun gamer-style charts with Pokemon-type themed palette |
| ⚔️ **Battle Predictor** | Logistic regression model predicting battle outcomes |
| 🏆 **Tournament Sim** | Round-robin tournament among top Pokemon |
| 🎯 **Type Chart** | Full 18x18 type effectiveness analysis |

---

## 🚀 Quick Start

```bash
# Clone the repo
git clone https://github.com/yourusername/pokemon-battle-predictor.git
cd pokemon-battle-predictor

# Install dependencies
pip install -r requirements.txt

# Step 1: Generate Pokemon data (800+ Pokemon!)
python data_builder.py

# Step 2: Run full analysis + generate all 12 charts!
python analyzer.py
```

---

## 📁 Project Structure

```
pokemon-battle-predictor/
├── data/
│   └── pokemon.csv              # 800+ Pokemon dataset
├── charts/                      # 12 fun visualizations 🎨
│   ├── 01_type_distribution.png
│   ├── 02_stat_boxplots.png
│   ├── 03_legendary_vs_normal.png
│   ├── 04_type_effectiveness_heatmap.png
│   ├── 05_generation_stats.png
│   ├── 06_scatter_power.png
│   ├── 07_speed_tier.png
│   ├── 08_type_composite.png
│   ├── 09_battle_predictor_accuracy.png
│   ├── 10_tournament_results.png
│   ├── 11_stat_correlation.png
│   └── 12_pokemon_dashboard.png
├── results/
│   └── battle_metrics.json      # ML model metrics
├── data_builder.py              # Pokemon data generator
├── battle_engine.py             # Battle prediction engine
├── analyzer.py                  # EDA + ML pipeline
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

---

## 🎨 Visualizations Gallery

| # | Chart | Description |
|---|-------|-------------|
| 1 | 🔥 Type Distribution | Pokemon count per primary type |
| 2 | 📦 Stat Boxplots | 6-panel stat distributions (HP/Atk/Def/SpA/SpD/Spd) |
| 3 | 🏆 Legendary vs Normal | Violin plots comparing legendary vs normal stats |
| 4 | 🎯 Type Effectiveness | 18x18 type effectiveness heatmap |
| 5 | 📈 Generation Stats | Power creep analysis across 8 generations |
| 6 | 💥 Scatter Power | Attack vs Defense (size = Base Total) |
| 7 | 💨 Speed Tiers | Speed tier distribution & Base Total by tier |
| 8 | 🧩 Type Combinations | Top 20 most common type combos |
| 9 | 🎯 Battle Predictor | ML model accuracy & feature importance |
| 10 | 🏆 Tournament | Round-robin tournament top 20 leaderboard |
| 11 | 🔗 Stat Correlation | Stat correlation heatmap |
| 12 | 🎮 Dashboard | Fun summary dashboard with KPI cards! |

---

## ⚔️ Battle Predictor

The battle predictor uses a **logistic regression** model with these features:

- 📊 **Stat Difference** - Total base stat advantage
- 🎯 **Type Advantage** - Effectiveness score based on type chart
- 💨 **Speed Difference** - Who strikes first
- 🏆 **Legendary Bonus** - Legendary status indicator

```python
from battle_engine import BattlePredictor

bp = BattlePredictor('data/pokemon.csv')
result = bp.predict_battle(0, 1)  # Compare first two Pokemon
print(f"Winner: {result['winner']} ({result['prob_a_wins']:.1%})")
```

---

## 🏆 Tournament Leaderboard

| Rank | Pokemon | Type | Base Total | Win Rate |
|------|---------|------|------------|----------|
| 🥇 | ??? | ??? | ??? | ???% |
| 🥈 | ??? | ??? | ??? | ???% |
| 🥉 | ??? | ??? | ??? | ???% |

> Run `python analyzer.py` to see the actual leaderboard!

---

## 🔬 Type Badges

<span style="background:#A8A878;color:white;padding:2px 8px;border-radius:4px;font-weight:bold">Normal</span>
<span style="background:#F08030;color:white;padding:2px 8px;border-radius:4px;font-weight:bold">Fire</span>
<span style="background:#6890F0;color:white;padding:2px 8px;border-radius:4px;font-weight:bold">Water</span>
<span style="background:#78C850;color:white;padding:2px 8px;border-radius:4px;font-weight:bold">Grass</span>
<span style="background:#F8D030;color:white;padding:2px 8px;border-radius:4px;font-weight:bold">Electric</span>
<span style="background:#98D8D8;color:white;padding:2px 8px;border-radius:4px;font-weight:bold">Ice</span>
<span style="background:#C03028;color:white;padding:2px 8px;border-radius:4px;font-weight:bold">Fighting</span>
<span style="background:#A040A0;color:white;padding:2px 8px;border-radius:4px;font-weight:bold">Poison</span>
<span style="background:#E0C068;color:white;padding:2px 8px;border-radius:4px;font-weight:bold">Ground</span>
<span style="background:#A890F0;color:white;padding:2px 8px;border-radius:4px;font-weight:bold">Flying</span>
<span style="background:#F85888;color:white;padding:2px 8px;border-radius:4px;font-weight:bold">Psychic</span>
<span style="background:#A8B820;color:white;padding:2px 8px;border-radius:4px;font-weight:bold">Bug</span>
<span style="background:#B8A038;color:white;padding:2px 8px;border-radius:4px;font-weight:bold">Rock</span>
<span style="background:#705898;color:white;padding:2px 8px;border-radius:4px;font-weight:bold">Ghost</span>
<span style="background:#7038F8;color:white;padding:2px 8px;border-radius:4px;font-weight:bold">Dragon</span>
<span style="background:#705848;color:white;padding:2px 8px;border-radius:4px;font-weight:bold">Dark</span>
<span style="background:#B8B8D0;color:white;padding:2px 8px;border-radius:4px;font-weight:bold">Steel</span>
<span style="background:#EE99AC;color:white;padding:2px 8px;border-radius:4px;font-weight:bold">Fairy</span>

---

## 📊 Key Findings

- 📈 **Power Creep is Real**: Each generation shows slightly higher average base totals
- 🏆 **Legendaries Dominate**: Average BST of 600+ vs ~400 for normals
- ⚡ **Speed is King**: Fast Pokemon dominate tournaments
- 🎯 **Type Advantage Matters**: Logistic model confirms type effectiveness as a key feature
- 💪 **Balanced Stats Win**: Highest tournament win rates go to well-rounded Pokemon

---

## 🛠️ Tech Stack

- **Python 3.8+** - Main language
- **Pandas** - Data wrangling
- **NumPy** - Numerical computations
- **Matplotlib + Seaborn** - Visualizations
- **Scikit-learn** - ML model
- **Scipy** - Statistical functions

---

## 📝 License

MIT License - Copyright (c) 2024 Farhan Ch

---

<p align="center">
  <img src="https://img.shields.io/badge/Made%20with-%E2%9D%A4%EF%B8%8F-red?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Pokemon-Data%20Science-9cf?style=for-the-badge" />
</p>

<p align="center">
  <sub>Gotta Analyze 'Em All! ⚡</sub>
</p>
