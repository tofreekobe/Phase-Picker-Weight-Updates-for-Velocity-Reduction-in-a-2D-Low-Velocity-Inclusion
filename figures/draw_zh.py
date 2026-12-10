"""Draw Chinese figures from the portable data extracts."""
from pathlib import Path
import runpy,sys
import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
H=Path(__file__).resolve().parent
ART=H/'art'
out=H/'zh'/'figures'
out.mkdir(parents=True,exist_ok=True)
save=Figure.savefig
def chinese(fig,path,*args,**kwargs):
    return save(fig,out/Path(path).name,*args,**kwargs)
Figure.savefig=chinese
for name in ['fig1.py','fig23.py','fig45.py','fig6.py']:
    script=ART/name
    sys.argv=[str(script)]
    sys.path.insert(0,str(ART))
    runpy.run_path(str(script),run_name='__main__')
