
import numpy as np

def generate_pct_marker_sections(pcts):
    r1 = 0
    r2=0
    xys = []
    for  pct in pcts:
        r2 += pct 
        x = np.cos(2 * np.pi * np.linspace(r1,r2))
        y = np.sin(2 * np.pi * np.linspace(r1,r2))
        xy = np.row_stack([[0, 0], np.column_stack([x, y])])
        r1 += pct
        xys.append(xy.copy())

    return xys

def get_all_marker_sections(results):
    all_markers = []
    for result in results:
        all_markers.append(generate_pct_marker_sections(result))
    return all_markers