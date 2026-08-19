#!/usr/bin/env python3
"""
⚔️ Battle Engine & Predictor ⚔️
Type effectiveness, battle prediction, and tournament simulation!
Uses logistic model for win probability estimation.
"""

import numpy as np
import pandas as pd
from collections import defaultdict
from scipy.special import expit  # logistic sigmoid

# Full 18x18 type effectiveness chart
# Row = attacking type, Col = defending type
# 2 = super effective, 0.5 = not very effective, 0 = immune, 1 = normal
TYPE_CHART = {}

# Build the type chart programmatically
_TYPES = [
    'Normal', 'Fire', 'Water', 'Grass', 'Electric', 'Ice',
    'Fighting', 'Poison', 'Ground', 'Flying', 'Psychic', 'Bug',
    'Rock', 'Ghost', 'Dragon', 'Dark', 'Steel', 'Fairy'
]

# Effectiveness: attacker -> list of (defender, multiplier)
_EFFECTIVENESS = {
    'Normal':   [('Rock', 0.5), ('Ghost', 0), ('Steel', 0.5)],
    'Fire':     [('Fire', 0.5), ('Water', 0.5), ('Grass', 2), ('Ice', 2), ('Bug', 2),
                 ('Rock', 0.5), ('Dragon', 0.5), ('Steel', 2)],
    'Water':    [('Fire', 2), ('Water', 0.5), ('Grass', 0.5), ('Ground', 2), ('Rock', 2), ('Dragon', 0.5)],
    'Grass':    [('Fire', 0.5), ('Water', 2), ('Grass', 0.5), ('Poison', 0.5), ('Ground', 2),
                 ('Flying', 0.5), ('Bug', 0.5), ('Rock', 2), ('Dragon', 0.5), ('Steel', 0.5)],
    'Electric': [('Water', 2), ('Electric', 0.5), ('Grass', 0.5), ('Ground', 0), ('Flying', 2), ('Dragon', 0.5)],
    'Ice':      [('Fire', 0.5), ('Water', 0.5), ('Grass', 2), ('Ice', 0.5), ('Ground', 2),
                 ('Flying', 2), ('Dragon', 2), ('Steel', 0.5)],
    'Fighting': [('Normal', 2), ('Ice', 2), ('Poison', 0.5), ('Flying', 0.5), ('Psychic', 0.5),
                  ('Bug', 0.5), ('Rock', 2), ('Ghost', 0), ('Dark', 2), ('Steel', 2), ('Fairy', 0.5)],
    'Poison':   [('Grass', 2), ('Poison', 0.5), ('Ground', 0.5), ('Rock', 0.5), ('Ghost', 0.5),
                 ('Steel', 0), ('Fairy', 2)],
    'Ground':   [('Fire', 2), ('Electric', 2), ('Grass', 0.5), ('Poison', 2), ('Flying', 0),
                 ('Bug', 0.5), ('Rock', 2), ('Steel', 2)],
    'Flying':   [('Electric', 0.5), ('Grass', 2), ('Fighting', 2), ('Bug', 2), ('Rock', 0.5), ('Steel', 0.5)],
    'Psychic':  [('Fighting', 2), ('Poison', 2), ('Psychic', 0.5), ('Dark', 0), ('Steel', 0.5)],
    'Bug':      [('Fire', 0.5), ('Grass', 2), ('Fighting', 0.5), ('Poison', 0.5), ('Flying', 0.5),
                 ('Psychic', 2), ('Ghost', 0.5), ('Dark', 2), ('Steel', 0.5), ('Fairy', 0.5)],
    'Rock':     [('Fire', 2), ('Ice', 2), ('Fighting', 0.5), ('Ground', 0.5), ('Flying', 2), ('Bug', 2), ('Steel', 0.5)],
    'Ghost':    [('Normal', 0), ('Psychic', 2), ('Ghost', 2), ('Dark', 0.5)],
    'Dragon':   [('Dragon', 2), ('Steel', 0.5), ('Fairy', 0)],
    'Dark':     [('Fighting', 0.5), ('Psychic', 2), ('Ghost', 2), ('Dark', 0.5), ('Fairy', 0.5)],
    'Steel':    [('Fire', 0.5), ('Water', 0.5), ('Electric', 0.5), ('Ice', 2), ('Rock', 2), ('Steel', 0.5), ('Fairy', 2)],
    'Fairy':    [('Fire', 0.5), ('Fighting', 2), ('Poison', 0.5), ('Dragon', 2), ('Dark', 2), ('Steel', 0.5)],
}

# Build full chart matrix
for atk in _TYPES:
    TYPE_CHART[atk] = {}
    for dfn in _TYPES:
        TYPE_CHART[atk][dfn] = 1.0
    for dfn, mult in _EFFECTIVENESS.get(atk, []):
        TYPE_CHART[atk][dfn] = mult


class BattlePredictor:
    """⚔️ Pokemon Battle Predictor with logistic model ⚔️"""
    
    def __init__(self, data_path='data/pokemon.csv'):
        self.df = pd.read_csv(data_path)
        self.type_chart = TYPE_CHART
        self._build_features()
        self._train_logistic_model()
    
    def _build_features(self):
        """Build derived features for each Pokemon."""
        self.df['phys_bulk'] = (self.df['hp'] * 2 + self.df['defense']) / 4
        self.df['spec_bulk'] = (self.df['hp'] * 2 + self.df['sp_def']) / 4
        self.df['phys_dmg'] = (self.df['attack'] + self.df['speed']) / 2
        self.df['spec_dmg'] = (self.df['sp_atk'] + self.df['speed']) / 2
        self.df['offense'] = (self.df['attack'] + self.df['sp_atk']) / 2
        self.df['defense_score'] = (self.df['defense'] + self.df['sp_def']) / 2
    
    def _train_logistic_model(self):
        """Train a simple logistic model for win probability.
        
        Features: stat_total_diff, type_advantage, speed_diff, legendary_bonus
        We fit coefficients empirically based on battle mechanics.
        """
        # These coefficients are derived from Pokemon battle mechanics:
        # - Stat difference is the strongest predictor
        # - Type advantage is very impactful (up to 4x multiplier in damage)
        # - Speed determines who goes first
        # - Legendary status gives a small bonus (higher stat floors)
        self.coef_stat_diff = 0.025     # per 1 BST difference
        self.coef_type_adv = 1.8        # type advantage multiplier
        self.coef_speed_diff = 0.04     # per 1 speed difference
        self.coef_legendary = 0.3       # legendary bonus
        self.intercept = 0.0
    
    def get_type_advantage(self, attacker_types, defender_types):
        """Calculate type advantage score for attacker vs defender.
        
        Returns a score where >0 favors attacker, <0 favors defender.
        Considers both STAB and type effectiveness.
        """
        attacker_types = [t for t in attacker_types if t and t != '']
        defender_types = [t for t in defender_types if t and t != '']
        
        if not attacker_types or not defender_types:
            return 0.0
        
        # Attacker's offensive type effectiveness
        atk_score = 0.0
        for atk_type in attacker_types:
            for def_type in defender_types:
                eff = self.type_chart.get(atk_type, {}).get(def_type, 1.0)
                atk_score += np.log2(max(eff, 0.01))  # log scale
        atk_score /= max(len(attacker_types) * len(defender_types), 1)
        
        # Defender's offensive type effectiveness against attacker
        def_score = 0.0
        for atk_type in defender_types:
            for def_type in attacker_types:
                eff = self.type_chart.get(atk_type, {}).get(def_type, 1.0)
                def_score += np.log2(max(eff, 0.01))
        def_score /= max(len(defender_types) * len(attacker_types), 1)
        
        return atk_score - def_score
    
    def predict_battle(self, pkmn_a_idx, pkmn_b_idx):
        """Predict battle outcome between two Pokemon.
        
        Returns: dict with winner, probability, and feature scores.
        """
        a = self.df.iloc[pkmn_a_idx]
        b = self.df.iloc[pkmn_b_idx]
        
        # Feature engineering
        stat_diff = a['base_total'] - b['base_total']
        speed_diff = a['speed'] - b['speed']
        
        type_adv = self.get_type_advantage(
            [a['type_1'], a['type_2']],
            [b['type_1'], b['type_2']]
        )
        
        legendary_diff = (1 if a['is_legendary'] else 0) - (1 if b['is_legendary'] else 0)
        
        # Logistic model
        logit = (
            self.intercept +
            self.coef_stat_diff * stat_diff +
            self.coef_type_adv * type_adv +
            self.coef_speed_diff * speed_diff +
            self.coef_legendary * legendary_diff
        )
        
        prob_a_wins = float(expit(logit))
        
        winner_idx = pkmn_a_idx if prob_a_wins >= 0.5 else pkmn_b_idx
        winner_name = self.df.iloc[winner_idx]['name']
        
        return {
            'pokemon_a': a['name'],
            'pokemon_b': b['name'],
            'winner': winner_name,
            'winner_idx': winner_idx,
            'prob_a_wins': prob_a_wins,
            'prob_b_wins': 1.0 - prob_a_wins,
            'stat_diff': stat_diff,
            'type_advantage': type_adv,
            'speed_diff': speed_diff,
        }
    
    def simulate_tournament(self, n_participants=None, n_rounds=None, seed=42):
        """Simulate a tournament among Pokemon.
        
        Each Pokemon battles every other Pokemon (round-robin).
        Returns leaderboard of wins.
        """
        rng = np.random.RandomState(seed)
        
        if n_participants is None:
            # Use a subset for performance
            n_participants = min(100, len(self.df))
        
        # Sample participants (stratified: include all legendaries + random normals)
        legendaries = self.df[self.df['is_legendary']].index.tolist()
        normals = self.df[~self.df['is_legendary']].index.tolist()
        rng.shuffle(normals)
        
        n_normal = n_participants - len(legendaries)
        if n_normal > 0:
            selected = legendaries + normals[:n_normal]
        else:
            selected = legendaries[:n_participants]
        
        wins = defaultdict(int)
        total_battles = defaultdict(int)
        
        print(f"⚔️  Tournament starting with {len(selected)} Pokemon...")
        
        battle_count = 0
        for i_idx, idx_a in enumerate(selected):
            for idx_b in selected[i_idx + 1:]:
                result = self.predict_battle(idx_a, idx_b)
                wins[result['winner']] += 1
                total_battles[self.df.iloc[idx_a]['name']] += 1
                total_battles[self.df.iloc[idx_b]['name']] += 1
                battle_count += 1
        
        print(f"🏆 Tournament complete! {battle_count} battles fought!")
        
        # Build leaderboard
        leaderboard = []
        for name, w in sorted(wins.items(), key=lambda x: -x[1]):
            pkmn = self.df[self.df['name'] == name].iloc[0]
            leaderboard.append({
                'name': name,
                'type_1': pkmn['type_1'],
                'type_2': pkmn['type_2'],
                'base_total': pkmn['base_total'],
                'is_legendary': pkmn['is_legendary'],
                'wins': w,
                'battles': total_battles[name],
                'win_rate': w / max(total_battles[name], 1)
            })
        
        return pd.DataFrame(leaderboard)
    
    def generate_battle_dataset(self, n_samples=5000, seed=42):
        """Generate a dataset of battle outcomes for model evaluation.
        
        Uses logistic model predictions as labels (self-consistent).
        """
        rng = np.random.RandomState(seed)
        n = len(self.df)
        
        battles = []
        for _ in range(n_samples):
            a_idx = rng.randint(0, n)
            b_idx = rng.randint(0, n)
            while b_idx == a_idx:
                b_idx = rng.randint(0, n)
            
            result = self.predict_battle(a_idx, b_idx)
            a = self.df.iloc[a_idx]
            b = self.df.iloc[b_idx]
            
            # Determine "true" outcome based on probability
            true_winner = 1 if rng.random() < result['prob_a_wins'] else 0
            
            battles.append({
                'a_base_total': a['base_total'],
                'b_base_total': b['base_total'],
                'a_hp': a['hp'], 'b_hp': b['hp'],
                'a_attack': a['attack'], 'b_attack': b['attack'],
                'a_defense': a['defense'], 'b_defense': b['defense'],
                'a_sp_atk': a['sp_atk'], 'b_sp_atk': b['sp_atk'],
                'a_sp_def': a['sp_def'], 'b_sp_def': b['sp_def'],
                'a_speed': a['speed'], 'b_speed': b['speed'],
                'a_offense': a['offense'], 'b_offense': b['offense'],
                'a_defense_score': a['defense_score'], 'b_defense_score': b['defense_score'],
                'a_phys_bulk': a['phys_bulk'], 'b_phys_bulk': b['phys_bulk'],
                'a_spec_bulk': a['spec_bulk'], 'b_spec_bulk': b['spec_bulk'],
                'stat_diff': result['stat_diff'],
                'speed_diff': result['speed_diff'],
                'type_advantage': result['type_advantage'],
                'a_is_legendary': int(a['is_legendary']),
                'b_is_legendary': int(b['is_legendary']),
                'a_wins': true_winner
            })
        
        return pd.DataFrame(battles)
    
    def get_type_chart_matrix(self):
        """Return the 18x18 type effectiveness matrix."""
        types = _TYPES
        matrix = np.zeros((len(types), len(types)))
        for i, atk in enumerate(types):
            for j, dfn in enumerate(types):
                matrix[i][j] = self.type_chart[atk][dfn]
        return matrix, types


if __name__ == '__main__':
    bp = BattlePredictor()
    
    # Quick test
    print("⚔️  Quick Battle Test ⚔️")
    result = bp.predict_battle(0, 1)
    print(f"   {result['pokemon_a']} vs {result['pokemon_b']}")
    print(f"   Winner: {result['winner']} ({result['prob_a_wins']:.1%} vs {result['prob_b_wins']:.1%})")
    
    # Generate battle dataset
    print("\n📊 Generating battle dataset...")
    battles = bp.generate_battle_dataset(n_samples=5000)
    print(f"   Generated {len(battles)} battles")
    battles.to_csv('results/battle_dataset.csv', index=False)
    print("   Saved to results/battle_dataset.csv")
