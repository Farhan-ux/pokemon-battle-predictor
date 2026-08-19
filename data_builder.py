#!/usr/bin/env python3
"""
🎮 Pokemon Data Builder 🔥
Generates 800+ Pokemon across 8 generations with realistic stats, types, and power creep!
"""

import numpy as np
import pandas as pd
import os
import random

random.seed(42)
np.random.seed(42)

# 18 Pokemon types
POKEMON_TYPES = [
    'Normal', 'Fire', 'Water', 'Grass', 'Electric', 'Ice',
    'Fighting', 'Poison', 'Ground', 'Flying', 'Psychic', 'Bug',
    'Rock', 'Ghost', 'Dragon', 'Dark', 'Steel', 'Fairy'
]

# Type frequency weights (how common each type is as primary)
TYPE_FREQ = {
    'Normal': 12, 'Water': 14, 'Grass': 10, 'Fire': 8, 'Electric': 6,
    'Ice': 4, 'Fighting': 7, 'Poison': 5, 'Ground': 5, 'Flying': 5,
    'Psychic': 6, 'Bug': 8, 'Rock': 5, 'Ghost': 4, 'Dragon': 4,
    'Dark': 5, 'Steel': 4, 'Fairy': 4
}

# Type combinations that are common/valid (type_1 -> possible type_2)
TYPE_COMBOS = {
    'Normal': ['Flying', 'Fairy', 'Psychic', 'Fighting'],
    'Fire': ['Flying', 'Dragon', 'Ground', 'Fighting', 'Steel', 'Psychic', 'Ice', 'Dark', 'Ghost', 'Rock', 'Normal', 'Grass'],
    'Water': ['Ice', 'Ground', 'Flying', 'Dragon', 'Steel', 'Psychic', 'Dark', 'Ghost', 'Rock', 'Fighting', 'Poison', 'Grass', 'Fairy', 'Normal', 'Electric', 'Fire', 'Bug'],
    'Grass': ['Poison', 'Flying', 'Ground', 'Dark', 'Psychic', 'Fighting', 'Steel', 'Dragon', 'Ghost', 'Fairy', 'Fire', 'Normal', 'Ice', 'Electric'],
    'Electric': ['Flying', 'Steel', 'Ice', 'Fairy', 'Ghost', 'Dark', 'Psychic', 'Fighting', 'Normal', 'Dragon', 'Grass', 'Fire', 'Water'],
    'Ice': ['Water', 'Ground', 'Flying', 'Psychic', 'Ghost', 'Steel', 'Dark', 'Fighting', 'Fairy', 'Dragon', 'Normal', 'Grass', 'Electric', 'Rock', 'Fire'],
    'Fighting': ['Dark', 'Psychic', 'Flying', 'Steel', 'Ice', 'Ground', 'Rock', 'Fire', 'Normal', 'Ghost', 'Poison', 'Bug', 'Electric', 'Fairy', 'Dragon'],
    'Poison': ['Ground', 'Flying', 'Dark', 'Psychic', 'Fighting', 'Bug', 'Grass', 'Fairy', 'Dragon', 'Ghost', 'Fire', 'Water', 'Steel', 'Rock', 'Ice', 'Normal'],
    'Ground': ['Flying', 'Rock', 'Steel', 'Dark', 'Ice', 'Fire', 'Water', 'Fighting', 'Dragon', 'Ghost', 'Bug', 'Electric', 'Grass', 'Poison', 'Psychic', 'Normal'],
    'Flying': ['Fire', 'Water', 'Dragon', 'Dark', 'Fighting', 'Psychic', 'Ice', 'Electric', 'Fairy', 'Steel', 'Ground', 'Normal', 'Ghost', 'Rock', 'Bug', 'Poison'],
    'Psychic': ['Fairy', 'Fighting', 'Ghost', 'Ice', 'Electric', 'Grass', 'Fire', 'Water', 'Dark', 'Steel', 'Ground', 'Flying', 'Dragon', 'Normal', 'Rock', 'Poison', 'Bug'],
    'Bug': ['Flying', 'Steel', 'Poison', 'Dark', 'Rock', 'Ground', 'Fighting', 'Fire', 'Water', 'Grass', 'Electric', 'Ghost', 'Psychic', 'Ice', 'Fairy', 'Dragon', 'Normal'],
    'Rock': ['Ground', 'Steel', 'Water', 'Fire', 'Fighting', 'Dark', 'Ice', 'Electric', 'Dragon', 'Flying', 'Ghost', 'Psychic', 'Grass', 'Poison', 'Bug', 'Normal', 'Fairy'],
    'Ghost': ['Dark', 'Psychic', 'Fire', 'Water', 'Grass', 'Electric', 'Ice', 'Dragon', 'Steel', 'Fighting', 'Poison', 'Fairy', 'Normal', 'Rock', 'Ground', 'Flying', 'Bug'],
    'Dragon': ['Fire', 'Water', 'Electric', 'Ice', 'Psychic', 'Ghost', 'Dark', 'Fighting', 'Flying', 'Ground', 'Steel', 'Grass', 'Fairy', 'Normal', 'Rock'],
    'Dark': ['Fire', 'Water', 'Ice', 'Psychic', 'Ghost', 'Fighting', 'Flying', 'Dragon', 'Steel', 'Ground', 'Grass', 'Poison', 'Bug', 'Electric', 'Fairy', 'Normal', 'Rock'],
    'Steel': ['Fairy', 'Flying', 'Dragon', 'Rock', 'Ground', 'Water', 'Fire', 'Ice', 'Psychic', 'Dark', 'Fighting', 'Electric', 'Ghost', 'Grass', 'Poison', 'Bug', 'Normal'],
    'Fairy': ['Flying', 'Steel', 'Psychic', 'Water', 'Electric', 'Ghost', 'Dark', 'Fire', 'Ground', 'Fighting', 'Poison', 'Grass', 'Ice', 'Dragon', 'Normal', 'Rock', 'Bug'],
}

# Generation configs: (count, legendary_count, base_stat_mean, base_stat_std)
GEN_CONFIGS = {
    1: (151, 5, 395, 95),     # Gen 1: Classic, moderate stats
    2: (100, 6, 400, 90),     # Gen 2: Slight bump
    3: (135, 9, 405, 100),    # Gen 3: Power creep begins
    4: (107, 8, 415, 105),    # Gen 4: Notable power creep
    5: (156, 11, 425, 108),   # Gen 5: Continued growth
    6: (72, 7, 430, 110),     # Gen 6: Mega era
    7: (88, 10, 440, 115),    # Gen 7: Z-moves
    8: (89, 11, 445, 118),    # Gen 8: Gigantamax
}

# Name syllable pools
PREFIXES = [
    'Char', 'Bulb', 'Squi', 'Pik', 'Eev', 'Snor', 'Lug', 'Mew', 'Gar', 'Drag',
    'Bla', 'Geng', 'Mach', 'Ala', 'Rhy', 'Arc', 'Tog', 'Tyra', 'Sala', 'Gyara',
    'Vap', 'Flar', 'Jol', 'Lea', 'Sce', 'Gro', 'Tort', 'Infer', 'Empo', 'Swam',
    'Star', 'Lux', 'Roser', 'Gall', 'Garch', 'Lucar', 'Togek', 'Zoro', 'Hydre',
    'Ches', 'Fro', 'Del', 'Braix', 'Tyran', 'Grenin', 'Row', 'Litt', 'Incine',
    'Decidu', 'Sobble', 'Intele', 'Rillab', 'Toxe', 'Cinder', 'Rival', 'Corvi',
    'Draga', 'Ursal', 'Baxca', 'Mira', 'Zac', 'Zam', 'Eter', 'Kubf', 'Ursh',
    'Blazi', 'Swam', 'Scep', 'Metag', 'Salam', 'Rayqu', 'Kyogr', 'Groudo', 'Palk',
    'Dialg', 'Gira', 'Cresse', 'Cober', 'Terrak', 'Viriz', 'Kelde', 'Meloet',
    'Xern', 'Yvelt', 'Zygar', 'Tapu', 'Solgal', 'Lunal', 'Necr', 'Magear',
    'Zacian', 'Zamaz', 'Eterna', 'Kubfu', 'Urshi', 'Regi', 'Lati', 'Heatr',
    'Volca', 'Coba', 'Aero', 'Cele', 'Jira', 'Shaym', 'Arce', 'Vict', 'Genes',
    'Dianc', 'Hoop', 'Volca', 'Meloe', 'Phion', 'Manap', 'Darkr', 'Shaym', 'Melo'
]

SUFFIXES = [
    'izard', 'basaur', 'rtle', 'achu', 'eevee', 'lax', 'ia', 'two', 'chomp', 'onite',
    'stoise', 'zard', 'teon', 'eon', 'ptile', 'gengar', 'mp', 'kazam', 'horn', 'anine',
    'cross', 'karp', 'dos', 'eon', 'tung', 'ile', 'vyle', 'nape', 'lisk', 'rand',
    'ptile', 'ray', 'ade', 'roth', 'mence', 'io', 'kiss', 'ark', 'igon',
    'pin', 'ak', 'phlosion', 'ninja', 'tini', 'inja', 'let', 'en', 'roar',
    'ueye', 'eon', 'oom', 'burst', 'don', 'ss', 'na', 'ke', 'th', 'el',
    'pult', 'una', 'lor', 'za', 'zenta', 'nus', 'fu', 'fu', 'na',
    'gon', 'pert', 'agross', 'mence', 'aza', 'ogre', 'on', 'ia', 'sia',
    'ga', 'tina', 'ion', 'orn', 'us', 'il', 'a', 'tas',
    'eas', 'alga', 'is', 'na', 'e', 'luna', 'oma', 'arna',
    'ian', 'enta', 'tus', 'na', 'na', 'as', 'os', 'ran', 'na',
    'bi', 'chi', 'on', 'i', 'in', 'ei', 'a', 'us', 'i', 'ect'
]

# Legendary-preferred types
LEGENDARY_TYPES = ['Dragon', 'Psychic', 'Flying', 'Fire', 'Water', 'Electric', 'Ice', 'Dark', 'Ghost', 'Fairy', 'Steel', 'Ground']


def generate_name(existing_names):
    """Generate a unique Pokemon name."""
    for _ in range(1000):
        prefix = random.choice(PREFIXES)
        suffix = random.choice(SUFFIXES)
        # Sometimes just use prefix
        name = prefix + suffix if random.random() > 0.1 else prefix + str(random.randint(2, 99))
        # Sometimes add a middle syllable
        if random.random() > 0.6:
            mid = random.choice(['li', 'ra', 'na', 'to', 'mi', 'se', 'go', 'da', 'ke', 'ri', 'zo', 'lu', 'ma'])
            name = prefix + mid + suffix
        if name not in existing_names:
            return name
    return prefix + str(random.randint(100, 999))


def generate_stats(generation, is_legendary):
    """Generate stats with power creep and legendary bonus."""
    gen_mean, gen_std = GEN_CONFIGS[generation][2], GEN_CONFIGS[generation][3]
    
    if is_legendary:
        base_total = int(np.clip(np.random.normal(620, 40), 570, 750))
    else:
        base_total = int(np.clip(np.random.normal(gen_mean, gen_std), 175, 600))
    
    # Stat allocation patterns
    patterns = ['balanced', 'tank', 'sweeper', 'wall', 'speedster', 'mixed']
    pattern = random.choice(patterns)
    
    if pattern == 'balanced':
        weights = [1, 1, 1, 1, 1, 1]
    elif pattern == 'tank':
        weights = [1.4, 0.8, 1.3, 0.7, 1.3, 0.5]
    elif pattern == 'sweeper':
        weights = [0.8, 1.4, 0.7, 1.3, 0.7, 1.2]
    elif pattern == 'wall':
        weights = [1.5, 0.6, 1.4, 0.6, 1.4, 0.5]
    elif pattern == 'speedster':
        weights = [0.9, 1.1, 0.8, 1.1, 0.8, 1.5]
    else:  # mixed
        weights = [1.1, 1.2, 0.9, 1.2, 0.9, 1.0]
    
    total_weight = sum(weights)
    raw_stats = []
    for w in weights:
        stat = (w / total_weight) * base_total * np.random.uniform(0.85, 1.15)
        raw_stats.append(max(5, int(stat)))
    
    # Ensure sum is close to base_total
    current_sum = sum(raw_stats)
    diff = base_total - current_sum
    # Distribute difference
    for i in range(abs(diff)):
        idx = i % 6
        if diff > 0:
            raw_stats[idx] += 1
        else:
            raw_stats[idx] = max(5, raw_stats[idx] - 1)
    
    hp, attack, defense, sp_atk, sp_def, speed = raw_stats
    
    return hp, attack, defense, sp_atk, sp_def, speed, sum(raw_stats)


def generate_pokemon():
    """Generate the full Pokemon dataset."""
    pokemon_list = []
    pokemon_id = 1
    existing_names = set()
    
    for gen in range(1, 9):
        count, leg_count, _, _ = GEN_CONFIGS[gen]
        
        # Generate legendary indices
        leg_indices = set(random.sample(range(count), min(leg_count, count)))
        
        for i in range(count):
            is_legendary = i in leg_indices
            
            name = generate_name(existing_names)
            existing_names.add(name)
            
            # Assign types
            if is_legendary:
                type_1 = random.choice(LEGENDARY_TYPES)
            else:
                # Weight by type frequency
                type_names = list(TYPE_FREQ.keys())
                type_weights = list(TYPE_FREQ.values())
                type_1 = random.choices(type_names, weights=type_weights, k=1)[0]
            
            # Type 2 (40% chance of having one)
            if random.random() < 0.40:
                possible_t2 = TYPE_COMBOS.get(type_1, POKEMON_TYPES)
                type_2 = random.choice(possible_t2)
                if type_2 == type_1:
                    type_2 = None
            else:
                type_2 = None
            
            # Stats
            hp, attack, defense, sp_atk, sp_def, speed, base_total = generate_stats(gen, is_legendary)
            
            # Physical characteristics
            if is_legendary:
                height_m = round(np.random.uniform(1.5, 15.0), 1)
                weight_kg = round(np.random.uniform(50.0, 900.0), 1)
                capture_rate = random.choices([3, 5, 15, 25, 45], weights=[3, 3, 2, 1, 1], k=1)[0]
            else:
                height_m = round(np.random.uniform(0.1, 4.0), 1)
                weight_kg = round(np.random.uniform(0.5, 350.0), 1)
                capture_rate = random.choices([45, 75, 120, 150, 200, 255], weights=[2, 3, 3, 3, 2, 1], k=1)[0]
            
            pokemon_list.append({
                'pokemon_id': pokemon_id,
                'name': name,
                'type_1': type_1,
                'type_2': type_2 if type_2 else '',
                'generation': gen,
                'is_legendary': is_legendary,
                'hp': hp,
                'attack': attack,
                'defense': defense,
                'sp_atk': sp_atk,
                'sp_def': sp_def,
                'speed': speed,
                'base_total': base_total,
                'height_m': height_m,
                'weight_kg': weight_kg,
                'capture_rate': capture_rate
            })
            
            pokemon_id += 1
        
        print(f"🎮 Generation {gen}: {count} Pokemon ({leg_count} legendary) ✅")
    
    df = pd.DataFrame(pokemon_list)
    print(f"\n🌟 Total Pokemon generated: {len(df)}")
    print(f"   🏆 Legendary: {df['is_legendary'].sum()}")
    print(f"   📊 Avg Base Total: {df['base_total'].mean():.1f}")
    
    return df


if __name__ == '__main__':
    os.makedirs('data', exist_ok=True)
    df = generate_pokemon()
    df.to_csv('data/pokemon.csv', index=False)
    print(f"\n💾 Saved to data/pokemon.csv")
    print(df.head(10).to_string(index=False))
