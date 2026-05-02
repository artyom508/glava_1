python -c "import pathlib; p = pathlib.Path('analysis.py'); p.write_text(r'''# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.preprocessing import LabelEncoder
import os

# Если у вас уже есть файл nhl_sample_500k.csv, загрузите его
# df = pd.read_csv('nhl_sample_500k.csv')
# ИНАЧЕ — используйте автоматическую загрузку через kagglehub
import kagglehub
path = kagglehub.dataset_download('martinellis/nhl-game-data')
file_path = os.path.join(path, 'game_plays.csv')
df_full = pd.read_csv(file_path)
df_full.columns = [c.lower() for c in df_full.columns]
df = df_full.sample(500000, random_state=42)
df = df[['game_id','period','time','x','y','home_score','away_score','event_length','event_type','team','outcome']]
df.to_csv('nhl_sample_500k.csv', index=False)

num_cols = ['period','time','x','y','home_score','away_score','event_length']
fig, axes = plt.subplots(3,3,figsize=(14,10))
axes = axes.flatten()
for i, col in enumerate(num_cols):
    df[col].dropna().hist(ax=axes[i], bins=40, edgecolor='black', alpha=0.7)
    axes[i].set_title(f'Распределение {col}')
for j in range(i+1, len(axes)): axes[j].set_visible(False)
plt.tight_layout(); plt.savefig('numeric_distributions.png'); plt.show()

shots = df[df['event_type'].isin(['SHOT','GOAL'])]
g = sns.jointplot(data=shots, x='x', y='y', kind='kde', cmap='Blues', fill=True)
g.fig.suptitle('Плотность бросков'); g.fig.tight_layout(); plt.savefig('shot_density.png'); plt.show()
plt.figure(figsize=(8,5)); sns.boxplot(data=df, x='period', y='time', palette='Set2')
plt.title('Время по периодам'); plt.savefig('time_by_period.png'); plt.show()
plt.figure(figsize=(10,6)); sns.countplot(data=df, x='event_type', hue='period', order=df['event_type'].value_counts().index)
plt.title('Типы событий по периодам'); plt.xticks(rotation=45); plt.savefig('event_period_count.png'); plt.show()

df_sample = df.sample(3000)
fig1 = px.scatter(df_sample, x='x', y='y', color='event_type', animation_frame='period', title='События по периодам')
fig1.write_html('interactive_scatter_periods.html')
fig2 = px.histogram(df, x='time', color='event_type', marginal='box', title='Время по типам событий')
fig2.write_html('interactive_time_histogram.html')

for col in ['x','y']:
    df[col] = df.groupby(['event_type','period'])[col].transform(lambda grp: grp.fillna(grp.median()))
df['event_length'] = df.groupby('event_type')['event_length'].transform(lambda grp: grp.fillna(grp.median()))

plt.figure(figsize=(8,6))
sns.heatmap(df[num_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0, square=True, linewidths=.5)
plt.title('Корреляционная матрица'); plt.tight_layout(); plt.savefig('corr_heatmap.png'); plt.show()

df['x_zone'] = pd.cut(df['x'], bins=20); df['y_zone'] = pd.cut(df['y'], bins=15)
heat = df[df['event_type'].isin(['SHOT','GOAL'])].pivot_table(index='y_zone', columns='x_zone', values='event_length', aggfunc='count')
plt.figure(figsize=(12,6)); sns.heatmap(heat, cmap='YlOrRd', cbar_kws={'label':'Броски'}); plt.title('Тепловая карта бросков'); plt.savefig('shot_heatmap.png'); plt.show()

initial = df.shape[0]; df.drop_duplicates(inplace=True); print(f'Удалено дубликатов: {initial - df.shape[0]}')

def outlier_stats(series):
    Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
    cnt = ((series < lower) | (series > upper)).sum()
    return cnt, lower, upper
for col in ['x','y','event_length']:
    cnt, low, high = outlier_stats(df[col])
    print(f'{col}: {cnt} выбросов ({cnt/len(df)*100:.2f}%), границы [{low:.2f}, {high:.2f}]')

goals = df[df['event_type'] == 'GOAL']; print(f'Число голов: {len(goals)}')
tor_3rd = df[(df['team'] == 'TOR') & (df['period'] == 3) & (df['home_score'] > 2)]; print(f'Событий TOR в 3-м периоде: {len(tor_3rd)}')
slot_shots = df[df['event_type'].isin(['SHOT','GOAL']) & (df['x'].between(-89,-60)) & (df['y'].between(-15,15))]; print(f'Бросков из слота: {len(slot_shots)}')

np.random.seed(42)
df['x_noisy'] = df['x'] + np.random.normal(0, 1, len(df))
df['y_noisy'] = df['y'] + np.random.normal(0, 1, len(df))

bins = [0,300,600,900,1200,1500]; labels = ['0-5 мин','5-10 мин','10-15 мин','15-20 мин','ОТ/буллиты']
df['time_phase'] = pd.cut(df['time'], bins=bins, labels=labels, right=False)

df['event_type'] = df['event_type'].str.upper().str.strip()
df['team'] = df['team'].str.upper().str.strip()

fig, axes = plt.subplots(1,3,figsize=(14,4))
for i, col in enumerate(['x_noisy','y_noisy','event_length']):
    df[col].hist(ax=axes[i], bins=40, edgecolor='black', alpha=0.7)
    axes[i].set_title(f'После обработки: {col}')
plt.tight_layout(); plt.savefig('after_processing_hist.png'); plt.show()

game_summary = df.groupby('game_id').agg(
    total_shots = ('event_type', lambda x: (x == 'SHOT').sum()),
    total_goals = ('event_type', lambda x: (x == 'GOAL').sum()),
    avg_event_length = ('event_length', 'mean'),
    max_home_score = ('home_score', 'max'),
    max_away_score = ('away_score', 'max')
).reset_index()
print(game_summary.head())

fig, ax = plt.subplots(1,2,figsize=(14,5))
df['event_type'].value_counts().plot(kind='bar', ax=ax[0], color='skyblue', edgecolor='black'); ax[0].set_title('Частота типов событий')
df['time_phase'].value_counts().plot(kind='bar', ax=ax[1], color='lightcoral', edgecolor='black'); ax[1].set_title('Фазы игры')
plt.tight_layout(); plt.savefig('cat_distributions.png'); plt.show()

le = LabelEncoder(); df['event_type_enc'] = le.fit_transform(df['event_type'])
team_dummies = pd.get_dummies(df['team'], prefix='team', drop_first=True).astype(int)
df = pd.concat([df, team_dummies], axis=1)
freq = df['time_phase'].value_counts(normalize=True)
df['time_phase_freq'] = df['time_phase'].map(freq)

if 'outcome' in df.columns:
    agg_outcome = df.dropna(subset=['outcome']).groupby('outcome')['event_length'].agg(['mean','min','max','count'])
    print(agg_outcome)

df['dangerous_moment'] = np.where(
    df['event_type'].isin(['SHOT','GOAL']) & df['x'].between(-89,-60) & df['y'].between(-15,15),
    'Yes', 'No')
print(df['dangerous_moment'].value_counts())
print('Первичный анализ завершён.')
''')"
