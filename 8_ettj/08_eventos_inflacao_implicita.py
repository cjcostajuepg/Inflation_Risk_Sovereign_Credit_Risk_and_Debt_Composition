"""Variação da inflação implícita de 5 anos em torno dos eventos do calendário fiscal (janela de dois dias,
do dia útil anterior ao seguinte ao evento, como na Tabela 9 do artigo). Média por tipo e sinal do evento, com o
desvio-padrão em dias sem evento; usa a série com média de três dias nas pontas e a série diária bruta.
Saída: eventos_inflacao_implicita.csv"""
import pandas as pd, numpy as np
B = pd.read_csv('bei_diaria.csv', parse_dates=['data']).set_index('data')
s = 100 * B.bei_5a; ma = s.rolling(3, center=True, min_periods=2).mean()
E = pd.read_csv('../5_eventos_fiscais/calendario_eventos_fiscais.csv', parse_dates=['data'])
idx = s.index
def jan(serie, d):
    i = idx.searchsorted(d)                     # dia do evento (ou próximo dia com negócio)
    if i - 1 < 0 or i + 1 >= len(idx): return np.nan
    return serie.iloc[i + 1] - serie.iloc[i - 1]
E['d_bei'] = [jan(s, d) for d in E.data]; E['d_bei_ma'] = [jan(ma, d) for d in E.data]
E['grupo'] = np.where(E.tipo == 'rating', 'Ratings', 'Política fiscal') + ': ' + np.where(E.sinal > 0, 'piora', 'melhora')
evd = set()
for d in E.data:
    i = idx.searchsorted(d); evd |= set(idx[max(i - 1, 0):i + 2])
base = pd.Series([s.iloc[i + 1] - s.iloc[i - 1] for i in range(1, len(idx) - 1) if idx[i] not in evd])
R = E.groupby('grupo').agg(n=('d_bei', 'size'), media=('d_bei', 'mean'), ep=('d_bei', lambda x: x.std() / np.sqrt(len(x))),
                           media_ma=('d_bei_ma', 'mean'), ep_ma=('d_bei_ma', lambda x: x.std() / np.sqrt(len(x))))
R['t'] = R.media / R.ep; R['t_ma'] = R.media_ma / R.ep_ma
R.to_csv('eventos_inflacao_implicita.csv')
print(R.round(2).to_string()); print('dp em dias sem evento (p.b.):', round(base.std(), 1))
F = E[(E.tipo != 'rating') & (E.sinal > 0)].sort_values('d_bei', ascending=False)
print(F[['data', 'evento', 'd_bei', 'd_bei_ma']].round(1).to_string(index=False))
