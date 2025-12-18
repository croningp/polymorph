import json
from pprint import pprint
f = '/mnt/d/projects/Polymorph/simulations/1701/exp_config.json'

d = json.load(open(f))


for k1, v1 in d['simulation'].items(): # k1 = polymorph name
	for k2, v2 in v1.items(): # k2 = parameter name
		if isinstance(v2, list):
			for i, e in enumerate(v2):
				d['simulation'][k1][k2][i] = '{:.3f}'.format(e)
		elif isinstance(v2,  float):
			d['simulation'][k1][k2] = '{:.3f}'.format(v2)
pprint(d['simulation'])
