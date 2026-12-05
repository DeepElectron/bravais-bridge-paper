"""Matched post-clipping controls. Local geometry only; no scientific engine."""
from pathlib import Path
import json, hashlib, time, csv
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree

H=Path(__file__).resolve().parent
R=H.parents[3]
B=R/'deliverables/parallel-research/physical-reference'
SOURCES={
    'parent':B/'gaa-joint4441-force-step-grace-001/input/candidate-metadata.json',
    'retained':B/'round3-controls-and-slab-convergence-20261116/control-a-no-registration/input/candidate-metadata.json',
    'ledger':B/'gaa-joint-conditioned-relaxation-r1-v5/input/pruned-atoms-ledger.json',
    'core':B/'gaa-joint4441-relaxation-r1/initial-core.json',
    'pruning_code':R/'tools/termination_and_anchoring.py',
}
def pin(p):
    b=p.read_bytes()
    return {'path':str(p.relative_to(R)), 'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}
def save(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
def main():
    assert not (H/'result.json').exists() and not (H/'protocol.json').exists()
    pins={k:pin(p) for k,p in SOURCES.items()}
    save(H/'protocol.json',{
        'scope':'Post-clipping control on one saved 4441-atom finite GAA inventory; not an independent CAD builder benchmark.',
        'sources':pins,'script':pin(Path(__file__)),
        'arms':['unchanged CAD-clipped inventory','original-C3 short-pair deletion, ascending identity order','original-C3 short-pair deletion, descending identity order','saved phase-selective spacer pruning, registration removed'],
        'short_pair_rule':'Strict distance < 0.8*(covalent radius_i+radius_j); radii Si1.11 Ti1.60 N0.71 W1.62 A. Greedy independent set, original frozen atoms retained first, two deterministic orderings. Remaining frozen-frozen violations reported.',
        'coordination_rule':'Same spacer region, unlike species within 2.25 A (actual saved producer rule); free graph-degree <2 is diagnostic, not measured chemical radical population.',
        'fixed_identities':'All arms protect same 489 original v5 anchor identities. No new anchors.',
        'no_new_scientific_threshold':True,'no_optimizer_or_force_credit':True,
        'cost':'Local CPU only; 4441 atoms, no remote write, no scientific engine, no paid resource.'})
    start=time.monotonic()
    parent=json.loads(SOURCES['parent'].read_text());a=parent['atoms'];n=len(a);assert n==4441
    retained=json.loads(SOURCES['retained'].read_text());ledger=json.loads(SOURCES['ledger'].read_text())
    ids=np.array([x['engine_id'] for x in a]);assert np.array_equal(ids,np.arange(1,n+1))
    xyz=np.array([x['xyz_A'] for x in a]);sp=np.array([x['species'] for x in a]);roles=np.array([x['region'] for x in a])
    keep={x['original_engine_id']-1 for x in retained['atoms']}
    frozen={retained['atoms'][i-1]['original_engine_id']-1 for i in retained['explicit_anchor_ids']}
    assert len(keep)==4360 and len(frozen)==489 and frozen<=keep
    for x in retained['atoms']:
        p=a[x['original_engine_id']-1]
        assert x['xyz_A']==p['xyz_A'] and x['source_key']==p['source_key']
    assert set(range(n))-keep=={x['original_engine_id']-1 for x in ledger['removed_atoms']}
    assert all(x['cutoff_A']==2.25 and x['unlike_species_only'] for x in ledger['removed_atoms'])
    radii=np.array([{'Si':1.11,'Ti':1.60,'N':.71,'W':1.62}[s] for s in sp])
    near=cKDTree(xyz).query_pairs(2.592,output_type='ndarray')
    dist=np.linalg.norm(xyz[near[:,0]]-xyz[near[:,1]],axis=1)
    short=near[dist<.8*(radii[near[:,0]]+radii[near[:,1]])]
    neighbors=[set() for _ in a]
    for i,j in short:neighbors[i].add(int(j));neighbors[j].add(int(i))
    def trim(order):
        selected=set(frozen)
        for i in order:
            if i not in frozen and not neighbors[i]&selected:selected.add(i)
        return selected
    spacer=np.flatnonzero(roles=='spacers');q=xyz[spacer]
    # Independent dense-distance crosscheck of every spacer graph edge.
    local=cKDTree(q).query_pairs(2.25,output_type='ndarray')
    edges={(int(spacer[i]),int(spacer[j])) for i,j in local if sp[spacer[i]]!=sp[spacer[j]]}
    d=np.linalg.norm(q[:,None,:]-q[None,:,:],axis=2)
    ii,jj=np.where(np.triu((d<=2.25)&(sp[spacer,None]!=sp[spacer][None,:]),1))
    assert edges=={(int(spacer[i]),int(spacer[j])) for i,j in zip(ii,jj)}
    core={i-1 for i in json.loads(SOURCES['core'].read_text())['roles']['contacts']['core_ids']};assert len(core)==197
    arms={'raw_clip':set(range(n)),'short_pair_ascending':trim(range(n)),
          'short_pair_descending':trim(range(n-1,-1,-1)),'phase_selective':keep}
    results={};rows=[]
    for name,k in arms.items():
        degree=Counter();keptedges=[(i,j) for i,j in edges if i in k and j in k]
        for i,j in keptedges:degree[i]+=1;degree[j]+=1
        si=[i for i in spacer if i in k];low=[i for i in si if degree[i]<2];free_low=[i for i in low if i not in frozen]
        adj={i:[] for i in si}
        for i,j in keptedges:adj[i].append(j);adj[j].append(i)
        unseen=set(si);components=[]
        while unseen:
            todo=[unseen.pop()];size=0
            while todo:
                v=todo.pop();size+=1
                for w in adj[v]:
                    if w in unseen:unseen.remove(w);todo.append(w)
            components.append(size)
        bad=[(int(i)+1,int(j)+1) for i,j in short if i in k and j in k]
        counts=Counter(sp[i] for i in si)
        results[name]={'atoms':len(k),'species':dict(Counter(sp[i] for i in k)),
            'roles':dict(Counter(roles[i] for i in k)), 'spacer_species':dict(counts),
            'spacer_N_over_Si':counts['N']/counts['Si'],
            'removed_original_ids':[i+1 for i in sorted(set(range(n))-k)],
            'crystalline_atoms_lost':sum(roles[i]!='spacers' for i in set(range(n))-k),
            'W_core_retained':len(core&k),'fixed_retained':len(frozen&k),
            'original_C3_short_pairs':bad,'spacer_graph_edges':len(keptedges),
            'spacer_graph_components':sorted(components,reverse=True),
            'spacer_degree_histogram':dict(Counter(degree[i] for i in si)),
            'spacer_free_degree_below_two_ids':[int(i)+1 for i in free_low],
            'spacer_fixed_degree_below_two_ids':[int(i)+1 for i in low if i in frozen],
            'all_retained_coordinates_identical_to_parent':True}
        for i in range(n):rows.append([name,i+1,sp[i],roles[i],i in k,i in frozen,degree[i] if i in si else ''])
    with (H/'per-atom-membership.csv').open('x') as f:
        w=csv.writer(f);w.writerow(['arm','original_id','species','role','retained','fixed','spacer_degree']);w.writerows(rows)
    save(H/'result.json',{'sources':pins,'script':pin(Path(__file__)), 'protocol':pin(H/'protocol.json'),
        'arms':results,'dense_spacer_graph_crosscheck':True,'scientific_engine_calls':0,
        'remote_writes':0,'wall_seconds':time.monotonic()-start,'per_atom_data':pin(H/'per-atom-membership.csv')})
    print(json.dumps({k:{'atoms':v['atoms'],'short_pairs':len(v['original_C3_short_pairs']),
        'free_low_degree':len(v['spacer_free_degree_below_two_ids']),'spacer_N_over_Si':v['spacer_N_over_Si']} for k,v in results.items()},indent=2))
if __name__=='__main__':main()
