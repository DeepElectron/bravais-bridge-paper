"""Explicit periodic source graph -> variable source slots -> finite lineage.

This module assigns no new contacts and uses no distance cutoff. Edges and
periodic images must be supplied by the source's own graph/provenance.
"""
from collections import Counter
import math


def periodic_source_from_edges(*, source_id, basis_ids, species, positions_A,
                               cell_columns_A, edges, graph_authority):
    """Adapt explicit undirected image edges to junction source.neighbor_slots.

    Each edge has left_basis_id, right_basis_id, right_image[3]. The image is
    the right endpoint's cell translation relative to the left endpoint.
    Reciprocal slots are generated; coordination is the actual graph degree.
    No coordination, chemical threshold or species template is invented.
    """
    ids=list(basis_ids); index={b:i for i,b in enumerate(ids)}
    if len(ids)!=len(index) or len(species)!=len(ids) or len(positions_A)!=len(ids):
        raise ValueError('Unique source basis identity/species/position coverage required')
    if not graph_authority: raise ValueError('Explicit source graph authority required')
    slots=[[] for _ in ids]; seen=set()
    for edge in edges:
        left,right=edge['left_basis_id'],edge['right_basis_id']; image=tuple(edge['right_image'])
        if left not in index or right not in index or len(image)!=3 or any(type(n) is not int for n in image):
            raise ValueError('Invalid source image edge')
        if left==right and image==(0,0,0): raise ValueError('Zero source self-edge')
        a=(left,right,image); b=(right,left,tuple(-v for v in image)); key=min(a,b)
        if key in seen: raise ValueError('Duplicate periodic source edge')
        seen.add(key)
        for h,n,im in (a,b):
            hi,ni=index[h],index[n]
            # A column cell, matching tools/junction_modeling.py's source contract.
            vector=[positions_A[ni][k]+sum(cell_columns_A[k][d]*im[d] for d in range(3))-positions_A[hi][k]
                    for k in range(3)]
            if not all(math.isfinite(v) for v in vector): raise ValueError('Nonfinite source vector')
            slots[hi].append(dict(basis_row=ni+1,tile_offset=list(im),vector_A=vector))
    for row in slots: row.sort(key=lambda r:(r['basis_row'],r['tile_offset']))
    return dict(source_id=source_id,basis_ids=ids,basis_species=list(species),basis_cartesian_A=positions_A,
        cell_columns_A=cell_columns_A,neighbor_slots=slots,neighbor_graph_authority=graph_authority,
        coordination_targets_by_basis={b:len(slots[i]) for i,b in enumerate(ids)},
        degree_histograms_by_species={s:dict(sorted(Counter(len(slots[i]) for i,v in enumerate(species) if v==s).items())) for s in sorted(set(species))},
        physical_credit='Source connectivity bookkeeping; no chemical/interface acceptance')


def source_slot_records(source, *, material, basis_row, tile, position_of,
                        regions_at, present_id_for_key):
    """Return the four public slot fields in the source's original slot order.

    basis_row is one-based; tile is the host's integer tile. Placement,
    membership and present-ID lookup retain the caller's numeric semantics.
    present_id_for_key receives the complete neighbor-key list.
    """
    ids=source['basis_ids']; records=[]
    for slot in source['neighbor_slots'][basis_row-1]:
        neighbor=ids[slot['basis_row']-1]
        target_tile=[a+b for a,b in zip(tile,slot['tile_offset'])]
        target_key=[material,source['source_id'],neighbor,*target_tile]
        position=position_of(neighbor,target_tile)
        regions=list(regions_at(position))
        serialized_position=position.tolist() if hasattr(position,'tolist') else list(position)
        records.append(dict(neighbor_key=target_key,position_A=serialized_position,
            inside_regions=regions,present_id=present_id_for_key(target_key)))
    return records


def finite_source_neighborhoods(source, *, material, lineage_rows, position_of,
                                regions_at, complete_domain_population):
    """Map source basis+periodic image through raw and retained lineage.

    position_of(basis_id, tile) returns the placed source-reference position;
    regions_at(position) returns actual CAD memberships, not guessed bonds.
    A missing site is CAD-cut only when the complete raw domain population is
    evidenced and the point is outside its own material. Inside missing sites
    remain unresolved. A deleted raw site is a pruning loss with its witness.
    Only retained hosts are returned; no coordinates or contacts are changed.
    """
    sid=source['source_id']; ids=source['basis_ids']; species=source['basis_species']
    index={b:i for i,b in enumerate(ids)}
    raw={}; retained={}; host_rows=[]
    def key(row):
        return (row['material'],row['source_id'],row['basis_id'],*(int(row[k]) for k in ('tx','ty','tz')))
    for row in lineage_rows:
        k=key(row)
        if k in raw: raise ValueError('Duplicate stable lineage identity')
        raw[k]=row
        if row['retained_id']:
            ident=int(row['retained_id'])
            if ident in retained: raise ValueError('Duplicate retained identity')
            retained[ident]=row
        if row['material']==material and row['source_id']==sid and row['retained_id']: host_rows.append(row)
    slots={}; hosts=[]
    def present_id_for_key(target_key):
        target=raw.get(tuple(target_key))
        return int(target['retained_id']) if target is not None and target['retained_id'] else None
    def placed_position(basis,target_tile):
        return list(position_of(basis,target_tile))
    for row in host_rows:
        bi=index[row['basis_id']]; host=int(row['retained_id']); tile=[int(row[k]) for k in ('tx','ty','tz')]
        if row['species']!=species[bi]: raise ValueError('Lineage species differs from source')
        mapped=source_slot_records(source,material=material,basis_row=bi+1,tile=tile,
            position_of=placed_position,regions_at=regions_at,present_id_for_key=present_id_for_key)
        records=[]
        for slot,record in zip(source['neighbor_slots'][bi],mapped):
            ni=slot['basis_row']-1; target=raw.get(tuple(record['neighbor_key']))
            regions=record['inside_regions']
            if target is None:
                disposition='CAD_CUT' if complete_domain_population and material not in regions else 'UNRESOLVED_MISSING_SOURCE_SITE'
                deletion=None
            elif target['retained_id']:
                disposition='RETAINED_SOURCE_EDGE'; deletion=None
            else:
                disposition='PRUNING_LOSS'
                deletion=dict(raw_id=int(target['raw_id']),witness_raw_id=int(target['removed_witness_raw_id']) if target['removed_witness_raw_id'] else None,
                    distance_A=float(target['removed_distance_A']) if target['removed_distance_A'] else None)
            if target is not None and (target['species']!=species[ni] or material not in regions):
                raise ValueError('Existing raw source site differs from species/CAD mapping')
            records.append(dict(record,
                source_neighbor_species=species[ni],source_periodic_image=slot['tile_offset'],
                neighbor_raw_id=None if target is None else int(target['raw_id']),
                source_disposition=disposition,pruning_witness=deletion,
                source_vector_A=slot['vector_A'],cross_material_new_contacts='UNASSIGNED_NO_RULE'))
        slots[host]=records
        hosts.append(dict(id=host,raw_id=int(row['raw_id']),species=row['species'],material=material,
            source_key=list(key(row)),source_coordination_target=len(records),
            retained_source_degree=sum(s['present_id'] is not None for s in records)))
    return dict(source_slots=slots,hosts=hosts,
        dispositions=dict(sorted(Counter(s['source_disposition'] for rs in slots.values() for s in rs).items())),
        missing_cross_material_rules=True,coordinate_changes=0,new_contact_assignments=0)
