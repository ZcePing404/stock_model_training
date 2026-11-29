import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import config
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.data.panel import load_panel
from src.features.mi import rank


def main():
    panel=load_panel()
    for horizon in config.HORIZONS:
        parts=panel.indices(horizon,config.MI_RANK_WINDOW)
        for phase in ('train','refit'):
            result=rank(panel,horizon,parts[phase],max_rows=config.MI_MAX_ROWS)
            path=config.PROCESSED_DIR/f'mi_{horizon}d_{phase}.csv'
            result.to_csv(path,index=False)
            top=result.head(20).iloc[::-1]
            fig,ax=plt.subplots(figsize=(9,7))
            ax.barh(top.feature.astype(str),top.mi_score.astype(float))
            ax.set(title=f'MI top 20 features: {horizon}d {phase}',xlabel='Mutual Information score')
            fig.tight_layout()
            chart=config.OUTPUT_DIR/'charts'/'mi_rankings'/f'MI_{horizon}d_{phase}.png'
            chart.parent.mkdir(parents=True,exist_ok=True)
            fig.savefig(chart,dpi=300,bbox_inches='tight');plt.close(fig)
            print(f'{horizon}d {phase}: {len(result)} features, '
                  f'{result.mi_sample_count.iloc[0]} training rows; top={result.feature.iloc[0]} '
                  f'(MI={result.mi_score.iloc[0]:.4f})',flush=True)


if __name__=='__main__':main()
