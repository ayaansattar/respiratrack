import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
COL = {'cough': '#257de0', 'throat_clear': '#f47230', 'speech': '#00b894', 'background': '#8a8a8a'}
NAME = {'cough': 'Cough', 'throat_clear': 'Throat clear', 'speech': 'Speech', 'background': 'Background'}
RAMP = ['#84b9f3', '#257de0', '#0f4a96']        # ordinal blue: E2, E3, E4
TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 11, 'axes.edgecolor': '#bbbbbb', 'axes.labelcolor': TXT2, 'xtick.color': TXT2,
                     'ytick.color': TXT2, 'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.titlecolor': TXT,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 100, 'savefig.dpi': 200,
                     'savefig.bbox': 'tight', 'savefig.facecolor': 'white'})
