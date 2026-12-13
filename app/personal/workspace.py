#!/usr/bin/python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Editable schemas and related synthetic tables, with no original rows in exports."""
import argparse
import copy
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
import pandas as pd
from dataset import profile, generate, validate, read_frame, write_frame, FORMATS


def save_rule_preset(path, tables, edits, relations, links, seed):
    """Save reviewed rules and column names, without input paths or original rows."""
    from operations import publish
    path = Path(path)
    data = {'format': 'mighty-synthetic-rules', 'version': 1, 'seed': int(seed),
            'columns': {name: list(frame.columns) for name, frame in tables.items()},
            'edits': edits, 'relations': relations, 'links': links}
    encoded = json.dumps(data, ensure_ascii=False, indent=2).encode()
    if len(encoded) > 2 * 1024 * 1024:
        raise ValueError('Rules exceed the 2 MiB preset limit')
    fd, temporary = tempfile.mkstemp(prefix='.mighty-rules-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(encoded)
        publish(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return {'preset': str(path), 'tables': len(tables), 'original_rows_saved': False}


def load_rule_preset(path, tables):
    path = Path(path)
    if path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError('Rules exceed the 2 MiB preset limit')
    data = json.loads(path.read_text())
    if data.get('format') != 'mighty-synthetic-rules' or data.get('version') != 1:
        raise ValueError('Unsupported rule preset')
    if data.get('columns') != {name: list(frame.columns) for name, frame in tables.items()}:
        raise ValueError('Load tables with the same names and columns before applying these rules')
    int(data['seed'])
    if set(data['edits']) - set(tables) or set(data['relations']) - set(tables):
        raise ValueError('Rules refer to unknown tables')
    # Reuse the normal schema/relationship validation before changing any editor controls.
    profile_tables(tables, data['edits'], data['relations'], data['links'])
    return data


def prepare_table(frame, edits=None, relations=None):
    edits, relations = edits or {}, relations or []
    if set(edits)-set(frame): raise ValueError('Unknown edited column')
    converted=frame.copy(deep=True)
    for name, edit in edits.items():
        kind=edit.get('type','auto')
        if kind=='auto': continue
        if kind in ('int','float'):
            values=pd.to_numeric(converted[name],errors='raise')
            if kind=='int' and ((values.dropna()%1)!=0).any(): raise ValueError('Noninteger values in '+name)
            converted[name]=values.astype('Int64' if kind=='int' else 'Float64')
        elif kind=='string': converted[name]=converted[name].astype('string')
        elif kind=='bool':
            values=converted[name]
            if not values.dropna().isin([True,False,0,1]).all(): raise ValueError('Boolean conversion requires 0/1 or true/false: '+name)
            converted[name]=values.astype('boolean')
        elif kind=='datetime': converted[name]=pd.to_datetime(converted[name],errors='raise')
        elif kind=='category': converted[name]=converted[name].astype('category')
        else: raise ValueError('Unknown column type')
    rules={'ids':[],'preserve_labels':[],'ordered':[],'equal':[],'within':{},'continuous':[]}
    for name,edit in edits.items():
        if edit.get('id'):rules['ids'].append(name)
        if edit.get('preserve_labels'):rules['preserve_labels'].append(name)
        if edit.get('continuous'):rules['continuous'].append(name)
    for relation in relations:
        kind,left,right=relation['kind'],relation['left'],relation['right']
        if left not in frame or right not in frame or left==right: raise ValueError('Choose two distinct columns')
        if kind=='within':
            rules['within'][left]=right
            if right not in rules['ids']:rules['ids'].append(right)
        elif kind in ('ordered','equal'):rules[kind].append([left,right])
        else:raise ValueError('Unknown relationship type')
    schema=profile(converted,rules)
    for item in schema['columns']:
        edit=edits.get(item['name'],{});kind=item['kind']
        if 'missing' in edit and edit['missing'] is not None:
            count=int(edit['missing'])
            if not 0<=count<=len(frame):raise ValueError('Missing count must be within table size')
            if ('groups' in item or kind=='empty') and count!=item['missing']:
                raise ValueError('Keep original missing count for IDs/all-missing columns')
            item['missing']=count;item['nullable']=count>0
            if count and kind=='int':item['dtype']='Int64'
            if count and kind=='bool':item['dtype']='boolean'
        for side in ('low','high'):
            if edit.get(side) not in (None,''):
                if kind=='int':
                    value=int(edit[side])
                    if str(value)!=str(edit[side]).strip() and float(edit[side])!=value:raise ValueError('Integer bounds required')
                    item[side]=value
                elif kind=='float':item[side]=float(edit[side])
                elif kind=='datetime':item[side]=pd.Timestamp(edit[side]).isoformat()
                else:raise ValueError('This column has no numeric/date range')
                item.pop('values',None)
        if kind in ('int','float','datetime'):
            low=pd.Timestamp(item['low']) if kind=='datetime' else item['low']
            high=pd.Timestamp(item['high']) if kind=='datetime' else item['high']
            if low>high:raise ValueError('Lower bound exceeds upper bound')
            if kind!='datetime' and not np.isfinite([low,high]).all():raise ValueError('Finite bounds required')
        if edit.get('allowed') is not None:
            values=edit['allowed']
            if not isinstance(values,list) or not values:raise ValueError('Response domain needs at least one value')
            if 'groups' in item:raise ValueError('IDs use group mapping, not a response domain')
            if kind=='int':
                if any(float(v)!=int(v) for v in values):raise ValueError('Integer response values required')
                values=[int(v) for v in values]
            elif kind=='float':values=[float(v) for v in values]
            elif kind=='bool':
                mapping={'true':True,'false':False,'1':True,'0':False}
                if any(str(v).lower() not in mapping for v in values):raise ValueError('Boolean responses require true/false')
                values=[mapping[str(v).lower()] for v in values]
            elif kind in ('text','category'):
                # Preserve numeric Parquet categories when their declared domain is numeric.
                old=item.get('values',[])
                if item['dtype']=='category' and old and all(isinstance(v,(int,float)) for v in old):
                    values=[float(v) if '.' in str(v) else int(v) for v in values]
                else:values=[str(v) for v in values]
                item['kind']='category'
            else:raise ValueError('Response lists are supported for numbers, booleans and text')
            if kind in ('int','float') and any(v<item['low'] or v>item['high'] for v in values):
                raise ValueError('Response value outside the reviewed range')
            item['values']=list(dict.fromkeys(values))
    sample=generate(schema,seed=0)
    report=validate(schema,sample)
    if not report['ok']:raise ValueError('Edited schema is inconsistent: '+str(report['issues']))
    return converted,schema


def profile_tables(tables, edits=None, relations=None, links=None):
    edits,relations,links=edits or {},relations or {},copy.deepcopy(links or [])
    if not tables:raise ValueError('Add at least one table')
    if any(not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,29}',name) for name in tables):
        raise ValueError('Table names must be safe identifiers, at most 30 characters')
    key_columns={name:set() for name in tables}
    for link in links:
        if set(link)!={'parent_table','parent_key','child_table','child_key'}:
            raise ValueError('Use one parent and child key per relationship')
        a,b=link['parent_table'],link['child_table']
        if a not in tables or b not in tables or a==b:raise ValueError('Choose two different loaded tables')
        for table,key in ((a,link['parent_key']),(b,link['child_key'])):
            if not isinstance(key,str) or key not in tables[table]:raise ValueError('Unknown relationship key')
            key_columns[table].add(key)
    converted,schemas={},{}
    for name,frame in tables.items():
        options=copy.deepcopy(edits.get(name,{}))
        for key in key_columns[name]:
            options.setdefault(key,{})['id']=True
            options[key].pop('allowed',None)
        for relation in relations.get(name,[]):
            if relation['kind'] in ('ordered','equal') and ({relation['left'],relation['right']}&key_columns[name]):
                raise ValueError('Do not order/equate relational keys; use the foreign-key selector')
            if relation['kind']=='within' and relation['left'] in key_columns[name]:
                raise ValueError('A foreign key cannot be replaced by a within-group rule')
        converted[name],schemas[name]=prepare_table(frame,options,relations.get(name))
    seen=set()
    for link in links:
        a,pk,b,fk=link['parent_table'],link['parent_key'],link['child_table'],link['child_key']
        target=(b,fk)
        if target in seen:raise ValueError('Each child key can reference one parent')
        seen.add(target)
        parent=converted[a][pk];child=converted[b][fk]
        for series in (parent,child):
            if isinstance(series.dtype,pd.CategoricalDtype) and pd.api.types.is_numeric_dtype(series.cat.categories.dtype):
                raise ValueError('Convert numeric categorical relationship keys explicitly to integer or string')
        if parent.isna().any() or not parent.is_unique:raise ValueError('Parent key must be unique and nonmissing: '+a+'.'+pk)
        index={value:i for i,value in enumerate(parent)}
        refs=[]
        for value in child:
            if pd.isna(value):refs.append(-1)
            elif value not in index:raise ValueError('Orphan key in '+b+'.'+fk+' (values omitted)')
            else:refs.append(index[value])
        link['parent_rows']=refs
    project={'version':1,'tables':schemas,'links':links,
             'notice':'Synthetic data. Review names, ranges, labels and relation patterns before sharing.'}
    generated=generate_tables(project,0)
    report=validate_tables(project,generated)
    if not report['ok']:raise ValueError('Related-table schema failed validation: '+str(report['issues']))
    return project


def key_assignments(project,rng):
    """Union key groups, assigning fresh shared aliases within every reviewed range."""
    columns={}
    for link in project['links']:
        for t,c in ((link['parent_table'],link['parent_key']),(link['child_table'],link['child_key'])):
            columns[t,c]=next(item for item in project['tables'][t]['columns'] if item['name']==c)
    parents={};colparents={col:col for col in columns}
    def root(parents,key):
        while parents[key]!=key:
            parents[key]=parents[parents[key]];key=parents[key]
        return key
    def union(parents,a,b):
        a,b=root(parents,a),root(parents,b)
        if a!=b:parents[b]=a
    for col,item in columns.items():
        for group in set(item['groups'])-{-1}:parents[col+(group,)]=col+(group,)
    for link in project['links']:
        a=(link['parent_table'],link['parent_key']);b=(link['child_table'],link['child_key'])
        union(colparents,a,b)
        pg,cg=columns[a]['groups'],columns[b]['groups']
        for i,ref in enumerate(link['parent_rows']):
            if ref>=0:union(parents,a+(pg[ref],),b+(cg[i],))
    components={}
    for node in parents:
        comp=root(colparents,node[:2]);cluster=root(parents,node)
        components.setdefault(comp,{}).setdefault(cluster,[]).append(node)
    values={}
    for component_index,(component,clusters) in enumerate(components.items()):
        numeric=[];textual=[]
        for cluster,nodes in clusters.items():
            kinds={columns[node[:2]]['kind'] for node in nodes}
            if kinds<= {'int','float'}:
                lo=max(columns[node[:2]]['low'] for node in nodes);hi=min(columns[node[:2]]['high'] for node in nodes)
                if int(lo)!=lo or int(hi)!=hi:raise ValueError('Noninteger relational IDs must be declared as strings')
                if 'float' in kinds and (abs(lo)>2**53 or abs(hi)>2**53):raise ValueError('Large floating-point IDs must be strings')
                if lo>hi:raise ValueError('Relational key ranges have no common values')
                numeric.append((cluster,int(lo),int(hi)))
            elif kinds<= {'text','category'}:textual.append(cluster)
            else:raise ValueError('Related keys must share integer or string semantics')
        if numeric and textual:raise ValueError('Convert related keys to compatible types in the editor')
        if numeric:
            # Interval matching guarantees distinct aliases when one exists; original values are not used.
            used={}
            def free(value):
                chain=[]
                while value in used:chain.append(value);value=used[value]
                for old in chain:used[old]=value
                return value
            assignment={}
            ordered=sorted(numeric,key=lambda x:(x[2],x[1]))
            for cluster,lo,hi in ordered:
                value=free(lo)
                if value>hi:raise ValueError('Key domains cannot represent the requested relations')
                assignment[cluster]=value;used[value]=value+1
            # Mix feasible assignments without breaking domain intersections or uniqueness.
            for _ in range(len(ordered)*4):
                i,j=rng.integers(0,len(ordered),size=2);a,alo,ahi=ordered[i];b,blo,bhi=ordered[j]
                va,vb=assignment[a],assignment[b]
                if alo<=vb<=ahi and blo<=va<=bhi:assignment[a],assignment[b]=vb,va
            values.update(assignment)
        else:
            order=list(rng.permutation(len(textual)))
            for cluster,index in zip(textual,order):values[cluster]=f'synthetic_key_{component_index+1}_{index+1:06d}'
    result={}
    for col,item in columns.items():
        data=[pd.NA if group<0 else values[root(parents,col+(group,))] for group in item['groups']]
        if item['dtype']=='category':series=pd.Series(pd.Categorical(data,ordered=item.get('ordered',False)))
        else:series=pd.Series(data,dtype=item['dtype'])
        result[col]=series
    return result


def generate_tables(project,seed=20261020):
    if project.get('version')!=1:raise ValueError('Unsupported related-table schema')
    rng=np.random.default_rng(seed)
    frames={name:generate(schema,int(rng.integers(0,2**31))) for name,schema in project['tables'].items()}
    for (table,column),series in key_assignments(project,rng).items():frames[table][column]=series
    return frames


def validate_tables(project,frames):
    reports={};issues=[]
    if set(frames)!=set(project['tables']):return {'ok':False,'tables':{},'relations':[],'issues':['Table set differs']}
    for name,schema in project['tables'].items():
        reports[name]=validate(schema,frames[name])
        if len(frames[name])!=schema['rows']:issues.append({'table':name,'check':'row_count'})
        if not reports[name]['ok']:issues.append({'table':name,'checks':reports[name]['issues']})
    links=[]
    for link in project['links']:
        a,pk,b,fk=link['parent_table'],link['parent_key'],link['child_table'],link['child_key']
        if pk not in frames[a] or fk not in frames[b]:
            item={k:v for k,v in link.items() if k!='parent_rows'};item['ok']=False
            links.append(item);issues.append({'relation':item});continue
        parent,child=frames[a][pk],frames[b][fk]
        unique=parent.notna().all() and parent.is_unique
        valid=bool(unique and len(child)==len(link['parent_rows']))
        if valid:
            for value,index in zip(child,link['parent_rows']):
                if index<0:
                    if not pd.isna(value):valid=False;break
                elif pd.isna(value) or value!=parent.iloc[index]:valid=False;break
        item={k:v for k,v in link.items() if k!='parent_rows'};item['ok']=bool(valid);links.append(item)
        if not valid:issues.append({'relation':item})
    return {'ok':not issues,'tables':reports,'relations':links,'issues':issues}


def write_tables(frames,destination,format):
    if format=='.xlsx':
        file=Path(destination)/'synthetic.xlsx'
        if file.exists():raise FileExistsError('Output exists')
        with pd.ExcelWriter(file,engine='openpyxl') as writer:
            for name,frame in frames.items():
                frame.to_excel(writer,sheet_name=name,index=False)
                for row in writer.sheets[name]:
                    for cell in row:
                        if cell.data_type=='f':cell.data_type='s'
    else:
        for name,frame in frames.items():write_frame(frame,Path(destination)/(name+format))


def export_tables(project,destination,seed=20261020,format='.csv'):
    if format not in FORMATS:raise ValueError('Unsupported output format')
    destination=Path(destination).absolute()
    if destination.exists() or destination.is_symlink():raise FileExistsError('Choose a new output directory')
    frames=generate_tables(project,seed);report=validate_tables(project,frames)
    if not report['ok']:raise ValueError('Synthetic validation failed: '+str(report['issues']))
    tmp=Path(tempfile.mkdtemp(prefix='.mighty-tables-',dir=destination.parent));tmp.chmod(0o700)
    try:
        source='#!/usr/bin/env python3\n# SPDX-License-Identifier: GPL-3.0-or-later\n# SYNTHETIC ONLY: no original file needed.\nimport argparse,json\nfrom pathlib import Path\nimport numpy as np\nimport pandas as pd\n\n'
        for fn in (generate,validate,write_frame,key_assignments,generate_tables,validate_tables,write_tables):source+=inspect.getsource(fn)+'\n\n'
        source+='PROJECT = json.loads('+repr(json.dumps(project,ensure_ascii=False))+')\n'
        source+=f'''if __name__=='__main__':
    p=argparse.ArgumentParser(description='Recreate related synthetic tables')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default={int(seed)})
    p.add_argument('--format',choices={FORMATS!r},default={format!r})
    a=p.parse_args()
    frames=generate_tables(PROJECT,a.seed)
    report=validate_tables(PROJECT,frames)
    if not report['ok']:raise SystemExit('Generated tables failed validation')
    a.output.mkdir(mode=0o700,exist_ok=False)
    write_tables(frames,a.output,a.format)
    (a.output/'validation.json').write_text(json.dumps(report,indent=2))
'''
        (tmp/'recreate.py').write_text(source)
        (tmp/'schema.json').write_text(json.dumps(project,ensure_ascii=False,indent=2)+'\n')
        (tmp/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        (tmp/'README.txt').write_text('SYNTHETIC / ARTIFICIAL\nReview column names, ranges, labels and key patterns before sharing. Not an anonymity guarantee.\nRecreate: python3 recreate.py --output new-directory\nDependencies: pandas/numpy; openpyxl for XLSX, pyarrow for Parquet.\n')
        write_tables(frames,tmp,format)
        for path in tmp.iterdir():path.chmod(0o600)
        if destination.exists():raise FileExistsError('Destination appeared during generation')
        tmp.rename(destination)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    return {'tables':{name:{'rows':len(frame),'columns':len(frame.columns)} for name,frame in frames.items()},'validation':report,'destination':str(destination)}


def load_project(path):
    path=Path(path).resolve();config=json.loads(path.read_text());tables={}
    for entry in config['tables']:
        file=Path(entry['input']);file=file if file.is_absolute() else path.parent/file
        name=entry['name']
        if name in tables:raise ValueError('Duplicate table name')
        tables[name]=read_frame(file,**entry.get('options',{}))
    edits={entry['name']:entry.get('edits',{}) for entry in config['tables']}
    relations={entry['name']:entry.get('relations',[]) for entry in config['tables']}
    return profile_tables(tables,edits,relations,config.get('links',[]))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path)
    p.add_argument('--output',type=Path);p.add_argument('--reviewed',action='store_true')
    p.add_argument('--format',choices=FORMATS,default='.csv');p.add_argument('--seed',type=int,default=20261020)
    a=p.parse_args();project=load_project(a.project)
    if a.output:
        if not a.reviewed:p.error('Inspect the schema before exporting with --reviewed')
        print(json.dumps(export_tables(project,a.output,a.seed,a.format),ensure_ascii=False,indent=2))
    else:print(json.dumps(project,ensure_ascii=False,indent=2))


if __name__=='__main__':
    try:main()
    except (ValueError,OSError,KeyError,ImportError) as error:raise SystemExit(str(error))
