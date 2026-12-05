"""Independent endpoint readback, executed only in the reviewed future batch."""
from fractions import Fraction
from itertools import combinations
import math
import struct
import time
import numpy as np


def det(a):
    a = [list(r) for r in a]; d = Fraction(1)
    for c in range(len(a)):
        r = next((r for r in range(c, len(a)) if a[r][c]), None)
        if r is None:
            return Fraction(0)
        if r != c:
            a[r], a[c] = a[c], a[r]; d = -d
        pivot = a[c][c]; d *= pivot
        for r in range(c+1, len(a)):
            t = a[r][c]/pivot
            for k in range(c+1, len(a)):
                a[r][k] -= t*a[c][k]
    return d


def audit(source, end, domain, quality, raw, deadline_CPU):
    start = time.process_time(); checks = []
    def test(name, ok, **detail):
        checks.append(dict(name=name, passed=bool(ok), **detail))
    def guard():
        if time.process_time() > deadline_CPU:
            raise RuntimeError('INDEPENDENT_READBACK_CPU_BUDGET_NO_RETRY')
    aa = sorted(source['atoms'], key=lambda a: a['id'])
    bb = sorted(end['atoms'], key=lambda a: a['id'])
    ids = [a['id'] for a in aa]; by = {a['id']: a for a in bb}; old = {a['id']: a for a in aa}
    assert [a['id'] for a in bb] == ids and len(set(ids)) == len(ids)
    test('all_identity_and_source_fields', all({k:v for k,v in a.items() if k!='xyz_A'} ==
         {k:v for k,v in b.items() if k!='xyz_A'} for a,b in zip(aa,bb)))
    for key in ['case_id','construction','transforms','phases','source_slots']:
        test('preserved_'+key, source[key] == end[key])
    rec = end['reconstruction']; x = raw['returned_variables']; nu = 3*len(ids)
    test('explicit_all_mobile_no_physical_pins', rec['mobile_atom_ids']==ids and
         rec['fixed_atom_ids']==[] and rec['physical_anchor_count']==0)
    test('formal_success', raw['coordinate_state']=='ACTUAL_OPTIMIZER_RETURN' and raw['solver']['success'])
    test('finite_return', all(math.isfinite(v) for v in x))
    test('materialized_return_bits', len(x)>=nu and all(struct.pack('<d',b['xyz_A'][k]) ==
         struct.pack('<d',a['xyz_A'][k]+x[3*r+k]) for r,(a,b) in enumerate(zip(aa,bb)) for k in range(3)))
    slots = {int(i):s for i,s in source['source_slots'].items()}; native=set(); contexts={}
    for i in ids:
        own=[]; inside=[]; across=[]; m=old[i]['material']
        for s in slots[i]:
            regions=s['inside_regions']; own.append(m in regions); inside.append(bool(regions))
            across.append(any(k!=m for k in regions)); j=s['present_id']
            if j is not None:
                assert old[j]['source_key']==s['neighbor_key'] and old[j]['material']==m and i!=j
                native.add(tuple(sorted((i,j))))
        contexts[i]='INTERIOR_INTERFACE' if all(inside) and any(across) else 'INTERIOR_BULK' if all(own) else 'CAD_BOUNDARY_SOURCE_CUT'
    cross={tuple(sorted(e)) for e in rec['target_cross_edges']}; wanted=native|cross
    test('all_native_identities', native=={tuple(e) for e in rec['native_edges']})
    test('only_cross_optional', all(old[i]['material']!=old[j]['material'] for i,j in cross))
    cutoffs={float(r['cutoff_A']) for r in quality['neighbor_rules']}
    assert len(cutoffs)==1 and all(r['allowed_species_pairs'] is None for r in quality['neighbor_rules'])
    cut2=Fraction(cutoffs.pop())**2; floor2=Fraction(quality['pair_floor_A'])**2
    p={i:list(map(Fraction,by[i]['xyz_A'])) for i in ids}
    p0={i:list(map(Fraction,old[i]['xyz_A'])) for i in ids}
    actual=set(); bad=[]; path_bad=[]
    for count,(i,j) in enumerate(combinations(ids,2)):
        if count%256==0: guard()
        v=[a-b for a,b in zip(p[i],p[j])]; d2=sum(t*t for t in v)
        if d2<=cut2: actual.add((i,j))
        if d2<floor2: bad.append([i,j])
        v0=[a-b for a,b in zip(p0[i],p0[j])]; dv=[a-b for a,b in zip(v,v0)]; vv=sum(t*t for t in dv)
        t=min(Fraction(1),max(Fraction(0),-sum(a*b for a,b in zip(v0,dv))/vv)) if vv else Fraction(0)
        if sum((a+t*b)**2 for a,b in zip(v0,dv))<floor2: path_bad.append([i,j])
    test('nominal_all_pair_floor',not bad, failed_pairs=bad)
    test('native_retained_in_actual_contacts',native<=actual, missing=[list(e) for e in sorted(native-actual)])
    test('actual_graph_equals_target',actual==wanted, extra=[list(e) for e in sorted(actual-wanted)],missing=[list(e) for e in sorted(wanted-actual)])
    test('straight_segment_pair_floor_only',not path_bad,failed_pairs=path_bad)
    cap2=Fraction(rec['per_atom_working_cap_A'])**2
    test('exact_nominal_cap',all(sum((a-b)**2 for a,b in zip(p[i],p0[i]))<=cap2 for i in ids))
    adj={i:set() for i in ids}
    for i,j in actual: adj[i].add(j); adj[j].add(i)
    seen=set(); queue=[ids[0]]
    while queue:
        i=queue.pop()
        if i not in seen: seen.add(i); queue.extend(adj[i]-seen)
    hosts=[i for i in ids if contexts[i]!='CAD_BOUNDARY_SOURCE_CUT']
    test('connected_no_isolates',seen==set(ids) and all(adj[i] for i in ids))
    test('all_degree_upper_four',all(len(adj[i])<=4 for i in ids))
    test('original_interior_degree_four',all(len(adj[i])==4 for i in hosts))
    test('no_triangles',not any(adj[i]&adj[j] for i,j in actual))
    test('source_contexts_preserved',{int(i):v for i,v in rec['original_source_cohorts'].items()}==contexts)
    g=domain['geometry']; R=float(domain['shape']['radius_A']); half=g['reference_arc_length_A']/2
    assert domain['shape']['sigma']==1 and g['origin_A']==[0.,0.,0.]
    assert g['frame_columns']==[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]
    outside=[]
    for b in bb:
        X,Y,Z=b['xyz_A']; q=[X,R*math.atan2(Y,R+Z),math.hypot(Y,R+Z)-R]
        for k,limits in enumerate(((0.,g['extrusion_X_A']),(-half,half),sorted({v for b in g['normal_bounds_A'].values() for v in b}))):
            for limit in limits:
                if abs(q[k]-limit)<=g['boundary_snap_A']: q[k]=limit
        lo,hi=g['normal_bounds_A'][b['material']]
        if not(R+Z>0 and 0<=q[0]<g['extrusion_X_A'] and -half<=q[1]<half and lo<=q[2]<hi): outside.append(b['id'])
    test('original_CAD_ownership',not outside,outside_ids=outside,arithmetic='Independent binary64 atan2/hypot and original snap; not exact transcendental proof')
    test('formal_cage_dimensions',len(x)==nu+4*len(hosts)); cage_bad=[]
    for h,i in enumerate(hosts):
        guard(); ns=sorted(adj[i])
        if len(ns)!=4 or len(x)!=nu+4*len(hosts): cage_bad.append(i); continue
        A=[[p[j][k]-p[i][k] for j in ns] for k in range(3)]+[[Fraction(1)]*4]
        D=det(A); bary=[]
        if D:
            for c in range(4):
                B=[row.copy() for row in A]
                for r in range(4): B[r][c]=Fraction(int(r==3))
                bary.append(det(B)/D)
        v=np.asarray([[float(p[j][k]-p[i][k]) for k in range(3)] for j in ns])
        shell=float(np.mean([np.linalg.norm(np.asarray(s['prebend_position_A'])-old[i]['prebend_xyz_A']) for s in slots[i]]))
        M=np.vstack([v.T/shell,np.ones(4)]); sv4=np.linalg.svd(M,compute_uv=False); sv3=np.linalg.svd(v[:3]-v[3],compute_uv=False)
        w=np.asarray(x[nu+4*h:nu+4*h+4]); rtol=quality['rank_rtol']
        if not(D and min(bary)>0 and min(w)>=1e-4 and sv4[-1]>rtol*sv4[0] and sv3[-1]>rtol*sv3[0] and np.max(np.abs(M@w-[0.,0.,0.,1.]))<=1e-8): cage_bad.append(i)
    test('rank_and_exact_positive_cages',not cage_bad,failed_host_ids=cage_bad)
    passed=all(c['passed'] for c in checks)
    return dict(status='PASS_LOCAL_ENDPOINT' if passed else 'FAIL_LOCAL_ENDPOINT',passed=passed,checks=checks,
                counts=dict(atoms=len(ids),native=len(native),cross=len(cross),interior=len(hosts)),
                CPU_seconds=time.process_time()-start,
                credit='One endpoint and straight-segment pair floor only; no native/CAD/cage whole-path, exact endpoint facet, engine, equilibrium or material-truth claim.')
