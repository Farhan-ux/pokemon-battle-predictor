#!/usr/bin/env python3
"""
🔍 Pokemon Stats Analyzer & Visualizer 🔍
Full EDA + ML pipeline with 12 fun gamer-style charts!
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager as fm
fm.fontManager.addfont('/usr/share/fonts/truetype/chinese/SarasaMonoSC-Regular.ttf')
fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SarasaMonoSC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from battle_engine import BattlePredictor

# ========== GAMER PALETTE ==========
POKEMON_PALETTE = [
    '#F08030', '#C03028', '#A890F0', '#A8A878', '#6890F0', '#78C850',
    '#F8D030', '#F85888', '#98D8D8', '#7038F8', '#705898', '#B8A038',
    '#E0C068', '#A0522D', '#B8B8D0', '#705030'
]

# Type-specific colors for 18 types
TYPE_COLORS = {
    'Normal': '#A8A878', 'Fire': '#F08030', 'Water': '#6890F0', 'Grass': '#78C850',
    'Electric': '#F8D030', 'Ice': '#98D8D8', 'Fighting': '#C03028', 'Poison': '#A040A0',
    'Ground': '#E0C068', 'Flying': '#A890F0', 'Psychic': '#F85888', 'Bug': '#A8B820',
    'Rock': '#B8A038', 'Ghost': '#705898', 'Dragon': '#7038F8', 'Dark': '#705848',
    'Steel': '#B8B8D0', 'Fairy': '#EE99AC'
}

STAT_NAMES = ['hp', 'attack', 'defense', 'sp_atk', 'sp_def', 'speed']
STAT_LABELS = ['HP', 'Attack', 'Defense', 'Sp. Atk', 'Sp. Def', 'Speed']
STAT_EMOJIS = ['❤️', '⚔️', '🛡️', '🔮', '✨', '💨']


def style_ax(ax, title='', xlabel='', ylabel=''):
    """Apply fun gamer styling to an axis."""
    ax.set_facecolor('white')
    ax.set_title(title, fontsize=14, fontweight='bold', color='#333333', pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=11, color='#555555')
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=11, color='#555555')
    ax.tick_params(colors='#666666', labelsize=9)
    for spine in ax.spines.values():
        spine.set_color('#DDDDDD')
        spine.set_linewidth(1.2)


# ========== CHART 1: Type Distribution ==========
def chart_01_type_distribution(df):
    """🔥 Pokemon count per primary type with fun bar chart!"""
    print("  📊 Chart 01: Type Distribution...")
    
    type_counts = df['type_1'].value_counts().sort_values(ascending=True)
    colors = [TYPE_COLORS.get(t, '#A8A878') for t in type_counts.index]
    
    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(type_counts.index, type_counts.values, color=colors, 
                   edgecolor='white', linewidth=1.5, height=0.7)
    
    # Add count labels
    for bar, val in zip(bars, type_counts.values):
        ax.text(val + 1, bar.get_y() + bar.get_height()/2, f'{val}',
                va='center', fontsize=10, fontweight='bold', color='#444444')
    
    style_ax(ax, '🎮 Pokemon Type Distribution', 'Count', '')
    ax.set_xlim(0, type_counts.max() * 1.12)
    ax.grid(axis='x', alpha=0.15, color='#888888')
    
    # Add emoji decoration
    fig.text(0.92, 0.92, '🔥', fontsize=30, transform=fig.transFigure, ha='center')
    fig.text(0.08, 0.92, '💧', fontsize=30, transform=fig.transFigure, ha='center')
    fig.text(0.92, 0.08, '🌿', fontsize=30, transform=fig.transFigure, ha='center')
    
    fig.savefig('charts/01_type_distribution.png', dpi=150, facecolor='white')
    plt.close(fig)


# ========== CHART 2: Stat Boxplots ==========
def chart_02_stat_boxplots(df):
    """📦 6-panel stat distributions!"""
    print("  📊 Chart 02: Stat Boxplots...")
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)
    
    for idx, (stat, label, emoji) in enumerate(zip(STAT_NAMES, STAT_LABELS, STAT_EMOJIS)):
        ax = axes[idx // 3][idx % 3]
        bp = ax.boxplot(df[stat].dropna(), patch_artist=True, widths=0.5,
                       boxprops=dict(facecolor=POKEMON_PALETTE[idx], alpha=0.7, edgecolor='white', linewidth=1.5),
                       medianprops=dict(color='#333333', linewidth=2),
                       whiskerprops=dict(color='#888888', linewidth=1.2),
                       capprops=dict(color='#888888', linewidth=1.2),
                       flierprops=dict(marker='o', markerfacecolor=POKEMON_PALETTE[idx], 
                                       markersize=4, alpha=0.5))
        
        mean_val = df[stat].mean()
        ax.axhline(mean_val, color='#FF4444', linestyle='--', linewidth=1.2, alpha=0.7)
        ax.text(1.3, mean_val, f'Mean: {mean_val:.0f}', fontsize=9, color='#FF4444', va='center')
        
        style_ax(ax, f'{emoji} {label} Distribution', '', label)
    
    fig.suptitle('📊 All Stat Distributions - Box Plot Gallery', fontsize=16, fontweight='bold', 
                 color='#333333', y=1.02)
    fig.savefig('charts/02_stat_boxplots.png', dpi=150, facecolor='white')
    plt.close(fig)


# ========== CHART 3: Legendary vs Normal ==========
def chart_03_legendary_vs_normal(df):
    """🏆 Violin plots comparing legendary vs normal stats!"""
    print("  📊 Chart 03: Legendary vs Normal...")
    
    df_melted = df.melt(id_vars=['is_legendary'], value_vars=STAT_NAMES,
                        var_name='stat', value_name='value')
    df_melted['legendary_label'] = df_melted['is_legendary'].map({True: '🏆 Legendary', False: '⭐ Normal'})
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)
    
    for idx, (stat, label, emoji) in enumerate(zip(STAT_NAMES, STAT_LABELS, STAT_EMOJIS)):
        ax = axes[idx // 3][idx % 3]
        data_stat = df_melted[df_melted['stat'] == stat]
        
        colors = ['#FFD700', '#6890F0']
        parts = ax.violinplot(
            [data_stat[data_stat['is_legendary']==False]['value'].dropna().values,
             data_stat[data_stat['is_legendary']==True]['value'].dropna().values],
            positions=[1, 2], showmeans=True, showmedians=True, widths=0.7
        )
        
        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(colors[i])
            pc.set_alpha(0.6)
            pc.set_edgecolor('white')
            pc.set_linewidth(1.5)
        
        for line_name in ['cbars', 'cmins', 'cmaxes', 'cmeans', 'cmedians']:
            if line_name in parts:
                parts[line_name].set_color('#444444')
                parts[line_name].set_linewidth(1.2)
        
        ax.set_xticks([1, 2])
        ax.set_xticklabels(['⭐ Normal', '🏆 Legendary'], fontsize=10)
        style_ax(ax, f'{emoji} {label}', '', label)
    
    fig.suptitle('🏆 Legendary vs Normal Pokemon - Stat Comparison', fontsize=16, 
                 fontweight='bold', color='#333333', y=1.02)
    fig.savefig('charts/03_legendary_vs_normal.png', dpi=150, facecolor='white')
    plt.close(fig)


# ========== CHART 4: Type Effectiveness Heatmap ==========
def chart_04_type_effectiveness_heatmap(bp):
    """🎯 18x18 type effectiveness heatmap!"""
    print("  📊 Chart 04: Type Effectiveness Heatmap...")
    
    matrix, types = bp.get_type_chart_matrix()
    
    fig, ax = plt.subplots(figsize=(14, 12))
    
    # Custom colormap: blue (0x) -> white (1x) -> red (2x)
    from matplotlib.colors import LinearSegmentedColormap
    colors_cmap = ['#1a1a2e', '#16213e', '#0f3460', '#533483', '#e94560', '#ff6b6b', '#ffd93d', '#ffffff']
    cmap = LinearSegmentedColormap.from_list('pokemon_type', 
        ['#3333AA', '#6666DD', '#FFFFFF', '#FF6666', '#DD3333'], N=256)
    
    im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=2, aspect='equal', interpolation='nearest')
    
    # Add text annotations
    for i in range(len(types)):
        for j in range(len(types)):
            val = matrix[i][j]
            if val == 0:
                txt = '0x'
                color = '#FFFFFF'
            elif val == 0.5:
                txt = '½x'
                color = '#666666'
            elif val == 1:
                txt = ''
                continue
            elif val == 2:
                txt = '2x'
                color = '#FFFFFF'
            else:
                txt = f'{val}x'
                color = '#FFFFFF'
            ax.text(j, i, txt, ha='center', va='center', fontsize=6.5, 
                    fontweight='bold', color=color)
    
    ax.set_xticks(range(len(types)))
    ax.set_yticks(range(len(types)))
    ax.set_xticklabels(types, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(types, fontsize=8)
    
    style_ax(ax, '🎯 Type Effectiveness Chart (Attacker → Defender)', 'Defending Type', 'Attacking Type')
    
    cbar = plt.colorbar(im, ax=ax, shrink=0.8, label='Effectiveness Multiplier')
    cbar.ax.tick_params(labelsize=9)
    
    fig.savefig('charts/04_type_effectiveness_heatmap.png', dpi=150, facecolor='white')
    plt.close(fig)


# ========== CHART 5: Generation Stats ==========
def chart_05_generation_stats(df):
    """📈 Average base total by generation - line + bar combo!"""
    print("  📊 Chart 05: Generation Stats...")
    
    gen_stats = df.groupby('generation').agg(
        avg_total=('base_total', 'mean'),
        avg_hp=('hp', 'mean'),
        avg_atk=('attack', 'mean'),
        avg_def=('defense', 'mean'),
        avg_spa=('sp_atk', 'mean'),
        avg_spd_def=('sp_def', 'mean'),
        avg_speed=('speed', 'mean'),
        count=('pokemon_id', 'count')
    ).reset_index()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)
    
    # Bar chart of avg base total
    bars = ax1.bar(gen_stats['generation'], gen_stats['avg_total'], 
                   color=POKEMON_PALETTE[:8], edgecolor='white', linewidth=1.5, width=0.7)
    for bar, val in zip(bars, gen_stats['avg_total']):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, 
                f'{val:.0f}', ha='center', fontsize=9, fontweight='bold', color='#444444')
    
    # Line overlay for trend
    ax1.plot(gen_stats['generation'], gen_stats['avg_total'], 'o--', color='#FF4444', 
             linewidth=2, markersize=8, markerfacecolor='#FF4444', markeredgecolor='white', zorder=5)
    
    style_ax(ax1, '📈 Average Base Total by Generation', 'Generation', 'Avg Base Total')
    ax1.set_xticks(range(1, 9))
    ax1.grid(axis='y', alpha=0.15)
    
    # Individual stat trends
    for stat, label, color, emoji in zip(STAT_NAMES, STAT_LABELS, 
            ['#FF6B6B', '#FF8E53', '#4ECDC4', '#45B7D1', '#96CEB4', '#DDA0DD'],
            STAT_EMOJIS):
        col = 'avg_speed' if stat == 'speed' else f'avg_{stat[:3]}' if stat != 'sp_atk' and stat != 'sp_def' else ('avg_spa' if stat == 'sp_atk' else 'avg_spd_def')
        if stat == 'sp_atk':
            col = 'avg_spa'
        elif stat == 'sp_def':
            col = 'avg_spd_def'
        elif stat == 'hp':
            col = 'avg_hp'
        elif stat == 'attack':
            col = 'avg_atk'
        elif stat == 'defense':
            col = 'avg_def'
        ax2.plot(gen_stats['generation'], gen_stats[col], 'o-', color=color, 
                linewidth=2, markersize=6, label=f'{emoji} {label}')
    
    style_ax(ax2, '📊 Individual Stat Trends by Generation', 'Generation', 'Average Stat')
    ax2.set_xticks(range(1, 9))
    ax2.legend(loc='upper left', fontsize=8, framealpha=0.9, edgecolor='#DDDDDD')
    ax2.grid(alpha=0.15)
    
    fig.suptitle('🎮 Generation Evolution - Power Creep Analysis', fontsize=16, 
                 fontweight='bold', color='#333333', y=1.02)
    fig.savefig('charts/05_generation_stats.png', dpi=150, facecolor='white')
    plt.close(fig)


# ========== CHART 6: Scatter Power ==========
def chart_06_scatter_power(df):
    """💥 Scatter: Attack vs Defense colored by type, sized by base_total!"""
    print("  📊 Chart 06: Scatter Power...")
    
    fig, ax = plt.subplots(figsize=(14, 10))
    
    types_present = df['type_1'].unique()
    for ptype in types_present:
        mask = df['type_1'] == ptype
        subset = df[mask]
        color = TYPE_COLORS.get(ptype, '#A8A878')
        ax.scatter(subset['attack'], subset['defense'], 
                   c=color, s=subset['base_total']/4, alpha=0.5,
                   edgecolors='white', linewidth=0.5, label=ptype)
    
    # Mark legendaries with star markers
    legendaries = df[df['is_legendary']]
    ax.scatter(legendaries['attack'], legendaries['defense'], 
               marker='*', s=200, c='#FFD700', edgecolors='#FF8C00', 
               linewidth=1.5, zorder=10, label='🏆 Legendary')
    
    # Add quadrant lines at median
    ax.axhline(df['defense'].median(), color='#999999', linestyle=':', alpha=0.5)
    ax.axvline(df['attack'].median(), color='#999999', linestyle=':', alpha=0.5)
    
    # Quadrant labels
    ax.text(df['attack'].max() * 0.95, df['defense'].max() * 0.95, '💪 Tanks',
            fontsize=12, ha='right', va='top', color='#4ECDC4', fontweight='bold', alpha=0.6)
    ax.text(df['attack'].max() * 0.95, df['defense'].min() * 1.1, '⚔️ Glass Cannons',
            fontsize=12, ha='right', va='bottom', color='#FF6B6B', fontweight='bold', alpha=0.6)
    ax.text(df['attack'].min() * 1.1, df['defense'].max() * 0.95, '🛡️ Walls',
            fontsize=12, ha='left', va='top', color='#6890F0', fontweight='bold', alpha=0.6)
    ax.text(df['attack'].min() * 1.1, df['defense'].min() * 1.1, '😅 Weaklings',
            fontsize=12, ha='left', va='bottom', color='#AAAAAA', fontweight='bold', alpha=0.6)
    
    style_ax(ax, '💥 Attack vs Defense (size = Base Total)', 'Attack', 'Defense')
    ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=8, 
              framealpha=0.9, ncol=2, edgecolor='#DDDDDD')
    ax.grid(alpha=0.1)
    
    fig.savefig('charts/06_scatter_power.png', dpi=150, facecolor='white')
    plt.close(fig)


# ========== CHART 7: Speed Tier ==========
def chart_07_speed_tier(df):
    """💨 Speed tier distribution!"""
    print("  📊 Chart 07: Speed Tiers...")
    
    def speed_tier(spd):
        if spd < 30: return '🐌 Very Slow (<30)'
        elif spd < 50: return '🐢 Slow (30-49)'
        elif spd < 70: return '🚶 Below Average (50-69)'
        elif spd < 90: return '🏃 Average (70-89)'
        elif spd < 110: return '⚡ Fast (90-109)'
        elif spd < 130: return '🚀 Very Fast (110-129)'
        else: return '💫 Speed Demon (130+)'
    
    df['speed_tier'] = df['speed'].apply(speed_tier)
    tier_order = ['🐌 Very Slow (<30)', '🐢 Slow (30-49)', '🚶 Below Average (50-69)',
                  '🏃 Average (70-89)', '⚡ Fast (90-109)', '🚀 Very Fast (110-129)', '💫 Speed Demon (130+)']
    
    tier_counts = df['speed_tier'].value_counts().reindex(tier_order).fillna(0)
    
    # Color gradient from slow (blue) to fast (red)
    tier_colors = ['#6666CC', '#5588DD', '#44AACC', '#44CC88', '#AACC44', '#DDAA44', '#FF5555']
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)
    
    # Bar chart
    bars = ax1.bar(range(len(tier_counts)), tier_counts.values, color=tier_colors,
                   edgecolor='white', linewidth=1.5, width=0.7)
    for bar, val in zip(bars, tier_counts.values):
        if val > 0:
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, 
                    f'{int(val)}', ha='center', fontsize=9, fontweight='bold', color='#444444')
    ax1.set_xticks(range(len(tier_counts)))
    ax1.set_xticklabels([t.split(' ', 1)[1] for t in tier_counts.index], rotation=25, ha='right', fontsize=8)
    style_ax(ax1, '💨 Speed Tier Distribution', 'Speed Tier', 'Pokemon Count')
    ax1.grid(axis='y', alpha=0.15)
    
    # Box plot by tier
    tier_data = []
    tier_labels_short = []
    for tier in tier_order:
        data = df[df['speed_tier'] == tier]['base_total'].dropna()
        if len(data) > 0:
            tier_data.append(data.values)
            tier_labels_short.append(tier.split(' ', 1)[1])
    
    bp = ax2.boxplot(tier_data, patch_artist=True, widths=0.6,
                     medianprops=dict(color='#333333', linewidth=2))
    for patch, color in zip(bp['boxes'], tier_colors[:len(tier_data)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
        patch.set_edgecolor('white')
        patch.set_linewidth(1.5)
    
    ax2.set_xticklabels(tier_labels_short, rotation=25, ha='right', fontsize=8)
    style_ax(ax2, '📊 Base Total by Speed Tier', 'Speed Tier', 'Base Total')
    ax2.grid(axis='y', alpha=0.15)
    
    fig.suptitle('💨 Speed Tier Analysis - Who Strikes First?', fontsize=16, 
                 fontweight='bold', color='#333333', y=1.02)
    fig.savefig('charts/07_speed_tier.png', dpi=150, facecolor='white')
    plt.close(fig)


# ========== CHART 8: Type Composite ==========
def chart_08_type_composite(df):
    """🧩 Stacked bar: most common type combinations!"""
    print("  📊 Chart 08: Type Combinations...")
    
    # Get type combos
    df['type_combo'] = df.apply(
        lambda r: f"{r['type_1']}/{r['type_2']}" if r['type_2'] and pd.notna(r['type_2']) and r['type_2'] != '' else r['type_1'],
        axis=1
    )
    
    combo_counts = df['type_combo'].value_counts().head(20)
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    colors_list = []
    for combo in combo_counts.index:
        t1 = combo.split('/')[0]
        colors_list.append(TYPE_COLORS.get(t1, '#A8A878'))
    
    bars = ax.barh(range(len(combo_counts)), combo_counts.values, 
                   color=colors_list, edgecolor='white', linewidth=1.5, height=0.7)
    
    for bar, val in zip(bars, combo_counts.values):
        ax.text(val + 0.3, bar.get_y() + bar.get_height()/2, f'{val}',
                va='center', fontsize=9, fontweight='bold', color='#444444')
    
    ax.set_yticks(range(len(combo_counts)))
    ax.set_yticklabels(combo_counts.index, fontsize=10)
    ax.invert_yaxis()
    style_ax(ax, '🧩 Top 20 Most Common Type Combinations', 'Count', '')
    ax.grid(axis='x', alpha=0.15)
    
    fig.savefig('charts/08_type_composite.png', dpi=150, facecolor='white')
    plt.close(fig)


# ========== CHART 9: Battle Predictor Accuracy ==========
def chart_09_battle_predictor_accuracy(bp):
    """🎯 Battle prediction model accuracy!"""
    print("  📊 Chart 09: Battle Predictor Accuracy...")
    
    # Generate battle dataset
    battles = bp.generate_battle_dataset(n_samples=5000, seed=42)
    
    feature_cols = ['stat_diff', 'speed_diff', 'type_advantage', 
                    'a_is_legendary', 'b_is_legendary',
                    'a_base_total', 'b_base_total',
                    'a_attack', 'b_attack', 'a_defense', 'b_defense',
                    'a_speed', 'b_speed',
                    'a_offense', 'b_offense', 'a_defense_score', 'b_defense_score',
                    'a_phys_bulk', 'b_phys_bulk', 'a_spec_bulk', 'b_spec_bulk']
    
    X = battles[feature_cols].values
    y = battles['a_wins'].values
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Logistic Regression
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    
    # Cross-validation scores
    cv_scores = cross_val_score(model, scaler.transform(X), y, cv=5, scoring='accuracy')
    
    # Feature importances (absolute coefficients)
    importances = np.abs(model.coef_[0])
    feat_importance = sorted(zip(feature_cols, importances), key=lambda x: -x[1])
    feat_names = [f[0] for f in feat_importance]
    feat_vals = [f[1] for f in feat_importance]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd', ax=ax1, 
                xticklabels=['B Wins', 'A Wins'], yticklabels=['B Wins', 'A Wins'],
                linewidths=2, linecolor='white', cbar_kws={'shrink': 0.8})
    style_ax(ax1, f'🎯 Confusion Matrix (Acc: {acc:.1%})', 'Predicted', 'Actual')
    
    # Feature importance
    colors_imp = [POKEMON_PALETTE[i % len(POKEMON_PALETTE)] for i in range(len(feat_names))]
    ax2.barh(range(len(feat_names[:12])), feat_vals[:12], color=colors_imp[:12],
             edgecolor='white', linewidth=1.5, height=0.7)
    ax2.set_yticks(range(len(feat_names[:12])))
    ax2.set_yticklabels(feat_names[:12], fontsize=9)
    ax2.invert_yaxis()
    style_ax(ax2, '📊 Feature Importance (Top 12)', 'Absolute Coefficient', '')
    ax2.grid(axis='x', alpha=0.15)
    
    fig.suptitle('⚔️ Battle Predictor ML Model Performance', fontsize=16, 
                 fontweight='bold', color='#333333', y=1.02)
    fig.savefig('charts/09_battle_predictor_accuracy.png', dpi=150, facecolor='white')
    plt.close(fig)
    
    metrics = {
        'accuracy': float(acc),
        'cv_mean': float(cv_scores.mean()),
        'cv_std': float(cv_scores.std()),
        'cv_scores': cv_scores.tolist(),
        'n_samples': len(battles),
        'n_features': len(feature_cols)
    }
    
    return metrics


# ========== CHART 10: Tournament Results ==========
def chart_10_tournament_results(bp):
    """🏆 Tournament simulation top 20!"""
    print("  📊 Chart 10: Tournament Results...")
    
    leaderboard = bp.simulate_tournament(n_participants=100, seed=42)
    top20 = leaderboard.head(20)
    
    fig, ax = plt.subplots(figsize=(14, 10))
    
    colors_t = []
    for _, row in top20.iterrows():
        if row['is_legendary']:
            colors_t.append('#FFD700')
        else:
            colors_t.append(TYPE_COLORS.get(row['type_1'], '#A8A878'))
    
    bars = ax.barh(range(len(top20)), top20['wins'].values, 
                   color=colors_t, edgecolor='white', linewidth=1.5, height=0.7)
    
    # Labels
    for i, (bar, (_, row)) in enumerate(zip(bars, top20.iterrows())):
        label = f"{row['name']} ({row['type_1']})" 
        if row['type_2'] and row['type_2'] != '':
            label += f"/{row['type_2']}"
        if row['is_legendary']:
            label = '🏆 ' + label
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f"{int(row['wins'])}W ({row['win_rate']:.0%})",
                va='center', fontsize=9, fontweight='bold', color='#444444')
    
    ax.set_yticks(range(len(top20)))
    labels = []
    for _, row in top20.iterrows():
        label = f"{row['name']}"
        if row['is_legendary']:
            label = '🏆 ' + label
        labels.append(label)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    style_ax(ax, '🏆 Tournament Top 20 - Round Robin Results', 'Wins', '')
    ax.grid(axis='x', alpha=0.15)
    
    fig.savefig('charts/10_tournament_results.png', dpi=150, facecolor='white')
    plt.close(fig)
    
    return leaderboard.head(20).to_dict('records')


# ========== CHART 11: Stat Correlation ==========
def chart_11_stat_correlation(df):
    """🔗 Stat correlation heatmap!"""
    print("  📊 Chart 11: Stat Correlation...")
    
    stat_cols = STAT_NAMES + ['base_total', 'height_m', 'weight_kg', 'capture_rate']
    corr = df[stat_cols].corr()
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r',
                center=0, ax=ax, linewidths=2, linecolor='white',
                vmin=-1, vmax=1, square=True,
                xticklabels=[s.replace('_', ' ').title() for s in stat_cols],
                yticklabels=[s.replace('_', ' ').title() for s in stat_cols],
                cbar_kws={'shrink': 0.8, 'label': 'Correlation'})
    
    style_ax(ax, '🔗 Pokemon Stat Correlation Matrix', '', '')
    ax.tick_params(axis='x', rotation=45, labelsize=9)
    ax.tick_params(axis='y', rotation=0, labelsize=9)
    
    fig.savefig('charts/11_stat_correlation.png', dpi=150, facecolor='white')
    plt.close(fig)


# ========== CHART 12: Pokemon Dashboard ==========
def chart_12_pokemon_dashboard(df, bp, metrics):
    """🎮 Fun summary dashboard!"""
    print("  📊 Chart 12: Pokemon Dashboard...")
    
    fig = plt.figure(figsize=(20, 16), facecolor='white')
    
    # Title
    fig.suptitle('🎮 POKEMON STATS ANALYSIS DASHBOARD 🎮', fontsize=24, 
                 fontweight='bold', color='#333333', y=0.98)
    fig.text(0.5, 0.955, 'Gotta Analyze \'Em All! | Data from 8 Generations',
             ha='center', fontsize=13, color='#777777', style='italic')
    
    # ---- KPI Cards (top row) ----
    kpi_data = [
        (f"🧬 {len(df)}", 'Total Pokemon', '#6890F0'),
        (f"🏆 {df['is_legendary'].sum()}", 'Legendaries', '#FFD700'),
        (f"📊 {df['base_total'].mean():.0f}", 'Avg Base Total', '#78C850'),
        (f"🎯 {metrics['accuracy']:.1%}", 'Model Accuracy', '#F08030'),
        (f"⚡ {df['speed'].max()}", 'Max Speed', '#F8D030'),
    ]
    
    for i, (val, label, color) in enumerate(kpi_data):
        ax_kpi = fig.add_axes([0.02 + i * 0.196, 0.89, 0.18, 0.06])
        ax_kpi.set_xlim(0, 1)
        ax_kpi.set_ylim(0, 1)
        ax_kpi.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=color, alpha=0.15, 
                                        edgecolor=color, linewidth=2, transform=ax_kpi.transData))
        ax_kpi.text(0.5, 0.65, val, fontsize=18, fontweight='bold', color=color,
                   ha='center', va='center', transform=ax_kpi.transAxes)
        ax_kpi.text(0.5, 0.2, label, fontsize=10, color='#666666',
                   ha='center', va='center', transform=ax_kpi.transAxes)
        ax_kpi.set_xticks([])
        ax_kpi.set_yticks([])
        for spine in ax_kpi.spines.values():
            spine.set_visible(False)
    
    # ---- Type pie chart (bottom left) ----
    ax_pie = fig.add_axes([0.03, 0.42, 0.28, 0.42])
    type_counts = df['type_1'].value_counts()
    pie_colors = [TYPE_COLORS.get(t, '#A8A878') for t in type_counts.index]
    wedges, texts, autotexts = ax_pie.pie(type_counts.values, labels=None, 
                                           colors=pie_colors, autopct='',
                                           startangle=90, pctdistance=0.85,
                                           wedgeprops=dict(width=0.5, edgecolor='white', linewidth=2))
    ax_pie.set_title('🔥 Type Distribution', fontsize=13, fontweight='bold', color='#333333', pad=10)
    ax_pie.legend(type_counts.index, loc='center left', bbox_to_anchor=(-0.15, -0.1),
                  fontsize=7, ncol=3, framealpha=0.9)
    
    # ---- Generation bar chart (bottom middle) ----
    ax_gen = fig.add_axes([0.36, 0.42, 0.28, 0.42])
    gen_counts = df['generation'].value_counts().sort_index()
    ax_gen.bar(gen_counts.index, gen_counts.values, color=POKEMON_PALETTE[:8], 
               edgecolor='white', linewidth=1.5, width=0.7)
    for i, (gen, cnt) in enumerate(zip(gen_counts.index, gen_counts.values)):
        ax_gen.text(gen, cnt + 1, str(cnt), ha='center', fontsize=9, 
                   fontweight='bold', color='#444444')
    ax_gen.set_title('🎮 Pokemon per Generation', fontsize=13, fontweight='bold', 
                     color='#333333', pad=10)
    ax_gen.set_xlabel('Generation', fontsize=10, color='#555555')
    ax_gen.set_ylabel('Count', fontsize=10, color='#555555')
    ax_gen.set_xticks(range(1, 9))
    ax_gen.grid(axis='y', alpha=0.15)
    ax_gen.tick_params(colors='#666666', labelsize=9)
    
    # ---- Stat radar / bar summary (bottom right) ----
    ax_stat = fig.add_axes([0.69, 0.42, 0.28, 0.42])
    stat_means = df[STAT_NAMES].mean()
    stat_stds = df[STAT_NAMES].std()
    x_pos = range(len(STAT_NAMES))
    ax_stat.bar(x_pos, stat_means, color=POKEMON_PALETTE[:6], edgecolor='white', 
                linewidth=1.5, width=0.6, yerr=stat_stds, capsize=4,
                error_kw={'color': '#888888', 'linewidth': 1, 'alpha': 0.5})
    ax_stat.set_xticks(x_pos)
    ax_stat.set_xticklabels([f'{e} {l}' for e, l in zip(STAT_EMOJIS, STAT_LABELS)], 
                             fontsize=9, rotation=30, ha='right')
    ax_stat.set_title('📊 Average Stats (± Std)', fontsize=13, fontweight='bold', 
                      color='#333333', pad=10)
    ax_stat.set_ylabel('Value', fontsize=10, color='#555555')
    ax_stat.grid(axis='y', alpha=0.15)
    ax_stat.tick_params(colors='#666666', labelsize=9)
    
    # ---- Legendary comparison mini bar (very bottom) ----
    ax_leg = fig.add_axes([0.36, 0.06, 0.28, 0.28])
    leg_stats = df[df['is_legendary']][STAT_NAMES].mean()
    norm_stats = df[~df['is_legendary']][STAT_NAMES].mean()
    x = np.arange(len(STAT_NAMES))
    width = 0.35
    ax_leg.bar(x - width/2, [leg_stats[s] for s in STAT_NAMES], width, 
               label='🏆 Legendary', color='#FFD700', edgecolor='white', linewidth=1.5, alpha=0.8)
    ax_leg.bar(x + width/2, [norm_stats[s] for s in STAT_NAMES], width,
               label='⭐ Normal', color='#6890F0', edgecolor='white', linewidth=1.5, alpha=0.8)
    ax_leg.set_xticks(x)
    ax_leg.set_xticklabels(STAT_LABELS, fontsize=8, rotation=30, ha='right')
    ax_leg.set_title('🏆 Legendary vs Normal', fontsize=13, fontweight='bold', 
                     color='#333333', pad=10)
    ax_leg.legend(fontsize=9, framealpha=0.9)
    ax_leg.grid(axis='y', alpha=0.15)
    ax_leg.tick_params(colors='#666666', labelsize=8)
    
    # ---- Quick stats text box (bottom left) ----
    ax_text = fig.add_axes([0.03, 0.06, 0.28, 0.28])
    ax_text.set_xlim(0, 1)
    ax_text.set_ylim(0, 1)
    ax_text.set_xticks([])
    ax_text.set_yticks([])
    for spine in ax_text.spines.values():
        spine.set_visible(False)
    
    fun_facts = [
        '🎮 FUN FACTS',
        '',
        f'🧬 Total Pokemon: {len(df)}',
        f'🏆 Legendaries: {df["is_legendary"].sum()} ({df["is_legendary"].mean():.1%})',
        f'📊 Strongest: {df.loc[df["base_total"].idxmax(), "name"]} (BST {df["base_total"].max()})',
        f'⚡ Fastest: {df.loc[df["speed"].idxmax(), "name"]} (Spd {df["speed"].max()})',
        f'❤️ Tankiest HP: {df.loc[df["hp"].idxmax(), "name"]} (HP {df["hp"].max()})',
        f'⚔️ Strongest Atk: {df.loc[df["attack"].idxmax(), "name"]} (Atk {df["attack"].max()})',
        f'🎯 Model Acc: {metrics["accuracy"]:.1%} (CV: {metrics["cv_mean"]:.1%}±{metrics["cv_std"]:.1%})',
        '',
        'Gotta Analyze Em All! ⚡'
    ]
    
    for i, line in enumerate(fun_facts):
        color = '#333333' if i == 0 else '#555555'
        weight = 'bold' if i == 0 or i == len(fun_facts)-1 else 'normal'
        size = 13 if i == 0 else 10
        ax_text.text(0.05, 0.95 - i * 0.085, line, fontsize=size, color=color,
                    fontweight=weight, va='top', transform=ax_text.transAxes)
    
    # ---- Top 5 strongest (bottom right) ----
    ax_top = fig.add_axes([0.69, 0.06, 0.28, 0.28])
    top5 = df.nlargest(5, 'base_total')
    ax_top.barh(range(5), top5['base_total'].values, 
                color=['#FFD700', '#C0C0C0', '#CD7F32', '#6890F0', '#78C850'],
                edgecolor='white', linewidth=1.5, height=0.6)
    names = []
    for _, row in top5.iterrows():
        n = f"{row['name']} ({row['type_1']}"
        if row['type_2'] and row['type_2'] != '':
            n += f"/{row['type_2']}"
        n += ')'
        if row['is_legendary']:
            n = '🏆 ' + n
        names.append(n)
    ax_top.set_yticks(range(5))
    ax_top.set_yticklabels(names, fontsize=8)
    ax_top.invert_yaxis()
    ax_top.set_title('💎 Top 5 Strongest Pokemon', fontsize=13, fontweight='bold', 
                     color='#333333', pad=10)
    ax_top.set_xlabel('Base Total', fontsize=10, color='#555555')
    ax_top.grid(axis='x', alpha=0.15)
    ax_top.tick_params(colors='#666666', labelsize=8)
    
    fig.savefig('charts/12_pokemon_dashboard.png', dpi=150, facecolor='white')
    plt.close(fig)


def main():
    """🎮 Run full analysis pipeline!"""
    print('=' * 60)
    print('  🎮 POKEMON STATS ANALYZER 🔍')
    print('  Gotta Analyze Em All!')
    print('=' * 60)
    
    # Load data
    print('\n📂 Loading data...')
    df = pd.read_csv('data/pokemon.csv')
    print(f'   ✅ Loaded {len(df)} Pokemon')
    
    # Initialize battle predictor
    print('\n⚔️  Initializing Battle Engine...')
    bp = BattlePredictor('data/pokemon.csv')
    print('   ✅ Battle Engine ready!')
    
    # Create output dirs
    os.makedirs('charts', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # Generate all charts
    print('\n🎨 Generating Visualizations...')
    print('-' * 40)
    
    chart_01_type_distribution(df)
    chart_02_stat_boxplots(df)
    chart_03_legendary_vs_normal(df)
    chart_04_type_effectiveness_heatmap(bp)
    chart_05_generation_stats(df)
    chart_06_scatter_power(df)
    chart_07_speed_tier(df)
    chart_08_type_composite(df)
    metrics = chart_09_battle_predictor_accuracy(bp)
    tournament_top20 = chart_10_tournament_results(bp)
    chart_11_stat_correlation(df)
    chart_12_pokemon_dashboard(df, bp, metrics)
    
    print('-' * 40)
    print('\n✅ All 12 charts generated!')
    
    # Save metrics
    results = {
        'model_accuracy': metrics['accuracy'],
        'cv_accuracy_mean': metrics['cv_mean'],
        'cv_accuracy_std': metrics['cv_std'],
        'cv_scores': metrics['cv_scores'],
        'total_pokemon': int(len(df)),
        'total_legendary': int(df['is_legendary'].sum()),
        'generations': int(df['generation'].nunique()),
        'tournament_top_5': tournament_top20[:5],
        'avg_base_total': float(df['base_total'].mean()),
        'strongest_pokemon': df.loc[df['base_total'].idxmax(), 'name'],
        'strongest_bst': int(df['base_total'].max()),
        'fastest_pokemon': df.loc[df['speed'].idxmax(), 'name'],
        'fastest_speed': int(df['speed'].max()),
    }
    
    with open('results/battle_metrics.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f'💾 Metrics saved to results/battle_metrics.json')
    
    print('\n' + '=' * 60)
    print('  🎉 ANALYSIS COMPLETE! 🎉')
    print('  Check the charts/ folder for all visualizations!')
    print('=' * 60)


if __name__ == '__main__':
    main()
