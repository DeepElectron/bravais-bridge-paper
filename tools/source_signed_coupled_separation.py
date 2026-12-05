"""Convex sufficient contact proposals with arbitrary explicit source degrees.

Only identity-frame signed circular CAD and finite FFF inventories are scoped.
Source ghosts remain native reference records. This is one numerical proposal,
not a chemical model, physical optimum or exact optimization certificate.
"""
import math
import time
import numpy as np


def propose_signed_circular_separation(model, pairs, *, domain,
        reference_source_edge_checks, material_cutoffs_A, anchor_ids,
        floor_A=1.4, construction_guard_A=1e-6, maxiter=200, ftol=1e-10,
        deadline_monotonic=None, on_prepared=None, on_solver_start=None,
        on_iteration=None, on_returned=None):
    """One SLSQP proposal; all endpoints free, all other atoms fixed.

For each affected pair r!=0, n=r/||r|| and n.(r+di-dj)>=floor+guard
is a sufficient ideal floor condition. Each incident source edge remains in
the convex ball ||r+di-dj||<=cutoff-guard, including two moving endpoints.
An inner circular-CAD family uses the upper radial ball, the original lower
radial tangent, and linear X/wedge bounds. These are sufficient ideal real
conditions, not complete geometry constraints. Binary64 output must undergo
the original actual-CAD and exact coordinate audit before geometry admission.
"""
    def require(ok, why):
        if not ok:
            raise ValueError(why)
    require(model.get('periodicity') == [False]*3 and
            model.get('construction',{}).get('geometry',{}).get('pbc') == [False]*3,
            'Matching explicit FFF declarations required')
    atoms = model['atoms']; byid = {a['id']: a for a in atoms}
    require(len(byid) == len(atoms), 'Distinct atom IDs required')
    require(pairs and all(len(p)==2 and p[0]!=p[1] and all(i in byid for i in p) for p in pairs),
            'Explicit retained pair identities required')
    pairs = sorted(set(tuple(sorted(p)) for p in pairs))
    movable = sorted({i for p in pairs for i in p}); mobile = set(movable)
    require(set(anchor_ids) <= set(byid) and not mobile.intersection(anchor_ids),
            'All contact endpoints must be free; original anchors cannot move')
    require(set(material_cutoffs_A) == {a['material'] for a in atoms},
            'Every material requires an explicit source cutoff')
    require(all(math.isfinite(float(v)) and float(v)>0 for v in
            [floor_A,construction_guard_A,ftol,*material_cutoffs_A.values()]) and
            type(maxiter) is int and maxiter>0, 'Positive finite proposal settings required')
    g, shape = domain['geometry'], domain['shape']
    sigma=shape['sigma']
    require(sigma in (-1,1) and np.array_equal(g.get('frame_columns',np.eye(3)),np.eye(3))
            and np.array_equal(g.get('origin_A',[0,0,0]),[0,0,0]),
            'Only identity-frame signed circular CAD is scoped')
    require(g['pbc']==[False]*3 and g==model['construction']['geometry'] and
            shape==model['construction']['CAD_shape'], 'Actual original CAD binding required')
    radius=float(shape['radius_A']); half=float(g['reference_arc_length_A'])/2
    guard=float(construction_guard_A); target=float(floor_A)+guard
    require(radius>0 and 0<half/radius<math.pi/2 and target>floor_A,
            'Regular convex CAD and guarded floor required')
    tangent=math.tan(half/radius); nx=len(movable); variable={i:k for k,i in enumerate(movable)}
    xyz={i:np.asarray(byid[i]['xyz_A'],dtype=float) for i in byid}
    require(all(p.shape==(3,) and np.isfinite(p).all() for p in xyz.values()),
            'Finite complete world coordinates required')
    slots=model['source_slots']; source_pairs=set()
    require({int(k) for k in slots}==set(byid), 'Full source slot inventory required')
    for i in byid:
        rows=slots.get(str(i),slots.get(i))
        for s in rows:
            j=s['present_id']
            if j is None:
                continue
            require(j in byid and j!=i and s['neighbor_key']==byid[j]['source_key'] and
                    byid[j]['material']==byid[i]['material'], 'Original source identity mismatch')
            reverse=slots.get(str(j),slots.get(j,[]))
            require(any(t['present_id']==i and t['neighbor_key']==byid[i]['source_key'] for t in reverse),
                    'Original retained source reciprocity required')
            source_pairs.add(tuple(sorted((i,j))))
    cached={tuple(r['atom_ids']):r for r in reference_source_edge_checks}
    require(len(cached)==len(reference_source_edge_checks) and set(cached)==source_pairs,
            'Complete saved retained-source checks must match actual source graph')
    rooms={}
    incident=sorted(p for p in source_pairs if mobile.intersection(p))
    for i in movable:
        lengths=[]
        for p in incident:
            if i not in p:
                continue
            row=cached[p]; n,d=row['squared_distance_exact_A2']
            require(row['material']==byid[i]['material'] and
                    row['source_cutoff_A']==material_cutoffs_A[byid[i]['material']] and
                    row['strict_source_cutoff_passed'], 'Cached original source cutoff binding required')
            lengths.append(float(material_cutoffs_A[byid[i]['material']])-math.sqrt(n/d))
        require(lengths and min(lengths)>0, 'Positive retained-source room required for every movable site')
        rooms[i]=min(lengths)
    weights=np.array([1/rooms[i] for i in movable],dtype=float)
    affected=sorted((i,j) for i in sorted(byid) for j in sorted(byid)
                    if i<j and (i in mobile or j in mobile))
    def incidence(edge_list):
        b=np.zeros((len(edge_list),nx))
        for row,(i,j) in enumerate(edge_list):
            if i in variable:b[row,variable[i]]=1
            if j in variable:b[row,variable[j]]=-1
        return b
    pair_b=incidence(affected)
    pair_r=np.array([xyz[i]-xyz[j] for i,j in affected])
    pair_norm=np.linalg.norm(pair_r,axis=1)
    require(np.isfinite(pair_norm).all() and np.all(pair_norm>0),
            'All affected original pair vectors must be nonzero')
    normals=pair_r/pair_norm[:,None]
    floor_jac=(pair_b[:,:,None]*normals[:,None,:]).reshape(len(affected),nx*3)
    floor_offset=np.einsum('ij,ij->i',normals,pair_r)-target
    source_b=incidence(incident)
    source_r=np.array([xyz[i]-xyz[j] for i,j in incident])
    source_limits=np.array([material_cutoffs_A[byid[i]['material']]-guard for i,j in incident])
    require(np.all(source_limits>0),'Positive inset source radii required')
    cad_a=[]; cad_b=[]; cad_labels=[]; radial_start=[]; radial_limit=[]
    cad_definition=[]
    for i in movable:
        k=variable[i]; p=xyz[i]; low,high=g['normal_bounds_A'][byid[i]['material']]
        lower,upper=sorted((radius+sigma*low,radius+sigma*high))
        lower+=guard;upper-=guard
        require(0<lower<upper and g['extrusion_X_A']>2*guard,'Positive inset CAD radii/X required')
        q=np.array([p[1],radius+sigma*p[2]]); unit=q/np.linalg.norm(q)
        def linear(label,coefficient,offset):
            row=np.zeros(nx*3);row[k*3:k*3+3]=coefficient
            cad_a.append(row);cad_b.append(float(offset));cad_labels.append([i,label])
        linear('X_inset_closed_lower',[1,0,0],p[0]-guard)
        linear('X_inset_open_upper',[-1,0,0],g['extrusion_X_A']-guard-p[0])
        linear('radial_inset_inner_tangent',[0,unit[0],sigma*unit[1]],unit@q-lower)
        linear('arc_inset_closed_lower_wedge',[0,1,sigma*tangent],q[0]+tangent*q[1]-guard)
        linear('arc_inset_open_upper_wedge',[0,-1,sigma*tangent],tangent*q[1]-q[0]-guard)
        radial_start.append(q);radial_limit.append(upper)
        cad_definition.append(dict(atom_id=i,material=byid[i]['material'],
            original_radial_unit=unit.tolist(),lower_radius_A=lower,inset_upper_radius_A=upper))
    cad_a=np.asarray(cad_a);cad_b=np.asarray(cad_b)
    linear_a=np.vstack((floor_jac,cad_a));linear_b=np.concatenate((floor_offset,cad_b))
    radial_start=np.asarray(radial_start);radial_limit=np.asarray(radial_limit)
    def check_deadline():
        if deadline_monotonic is not None and time.monotonic()>deadline_monotonic:
            raise TimeoutError('Sole coupled proposal wall deadline exhausted')
    def constraints(x):
        check_deadline();delta=np.asarray(x).reshape(nx,3)
        source=source_r+source_b@delta;radial=radial_start+delta[:,1:]*np.array([1.,sigma])
        return np.concatenate((linear_a@x+linear_b,
            source_limits**2-np.einsum('ij,ij->i',source,source),
            radial_limit**2-np.einsum('ij,ij->i',radial,radial)))
    def constraint_jacobian(x):
        check_deadline();delta=np.asarray(x).reshape(nx,3)
        source=source_r+source_b@delta;radial=radial_start+delta[:,1:]*np.array([1.,sigma])
        sj=(-2*source_b[:,:,None]*source[:,None,:]).reshape(len(incident),nx*3)
        rj=np.zeros((nx,nx*3))
        for k in range(nx):rj[k,k*3+1:k*3+3]=-2*radial[k]*np.array([1.,sigma])
        return np.vstack((linear_a,sj,rj))
    def objective(x):
        check_deadline();delta=np.asarray(x).reshape(nx,3)
        return float(.5*np.sum(weights[:,None]*delta*delta))
    def gradient(x):
        check_deadline();return (weights[:,None]*np.asarray(x).reshape(nx,3)).ravel()
    prepared=dict(signed_sigma=sigma,coordinate_system='World XYZ unchanged; radial q=(Y,R+sigma Z), deltaq=(deltaY,sigma deltaZ)',
        world_coordinate_reflection_applied=False,movable_ids=movable,fixed_ids=sorted(set(byid)-mobile),
        floor_A=float(floor_A),construction_guard_A=guard,guarded_floor_A=target,
        source_cutoffs_A=dict(material_cutoffs_A),retained_source_room_A={str(i):rooms[i] for i in movable},
        objective_definition='.5 sum_i (1/m_i) ||delta_i||^2 in A^2/A; arbitrary actual source degree',
        weights_inverse_A={str(i):float(weights[variable[i]]) for i in movable},
        all_affected_atom_pairs=[list(p) for p in affected],floor_halfspace_count=len(affected),
        incident_source_edges=[list(p) for p in incident],
        both_movable_source_edges=[list(p) for p in incident if set(p)<=mobile],
        CAD_linear_labels=cad_labels,CAD_radial_definition=cad_definition,
        scope='Convex sufficient family in ideal real arithmetic; original exact acceptance unchanged; no chemical or global geometry/physical optimum',
        floating_scope='Directions, sqrt/tan and solver arithmetic are binary64 proposals; require posterior original exact floor/source audit and actual CAD')
    if on_prepared:on_prepared(prepared)
    iterations=[]
    def iteration(x):
        c=constraints(x)
        row=dict(iteration=len(iterations)+1,delta_A=np.asarray(x).reshape(nx,3).tolist(),
            objective=objective(x),minimum_family_residual=float(np.min(c)),
            negative_family_residual_count=int(np.count_nonzero(c<0)))
        iterations.append(row)
        if on_iteration:on_iteration(row)
    from scipy.optimize import minimize
    if on_solver_start:on_solver_start()
    raw=minimize(objective,np.zeros(nx*3),jac=gradient,method='SLSQP',
        constraints=[dict(type='ineq',fun=constraints,jac=constraint_jacobian)],
        callback=iteration,options=dict(maxiter=maxiter,ftol=ftol,disp=False))
    def scalar_or_list(value):
        if isinstance(value,np.ndarray):return value.tolist()
        if isinstance(value,np.generic):return value.item()
        return value
    returned={k:scalar_or_list(v) for k,v in raw.items()}
    if on_returned:on_returned(returned)
    x=np.asarray(raw.x);require(x.shape==(nx*3,) and np.isfinite(x).all(),
            'Sole returned coordinates must be finite')
    residual=constraints(x);a=len(affected);b=a+len(cad_b);c=b+len(incident)
    updates={i:(xyz[i]+x.reshape(nx,3)[variable[i]]).tolist() for i in movable}
    return dict(status='FORMAL_RETURNED_ENDPOINT_NOT_QUALIFIED',solver_calls=1,
        prepared=prepared,optimizer_return=returned,iterations=iterations,
        coordinate_updates_A=updates,
        actual_displacements_A={i:(np.asarray(updates[i])-xyz[i]).tolist() for i in movable},
        final_family_residuals=dict(floor_halfspaces_A=residual[:a].tolist(),
            CAD_linear_A=residual[a:b].tolist(),source_balls_A2=residual[b:c].tolist(),
            CAD_upper_radial_balls_A2=residual[c:].tolist(),
            minimum=float(np.min(residual)),negative_count=int(np.count_nonzero(residual<0))),
        qualified=False,physical_credit='NONE',engine_credit='NONE',
        reference_ghosts_updated=False,optimizer_credit='Numerical SLSQP return only; no exact KKT or global-optimum certificate')
