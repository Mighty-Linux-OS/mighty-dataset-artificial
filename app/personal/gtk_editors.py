# SPDX-License-Identifier: GPL-3.0-or-later
"""Native GTK widgets; backends remain usable without importing GUI libraries."""
import re


def attach_editors(Gtk,tr):
    def drop(values,active=0):
        widget=Gtk.DropDown.new_from_strings(list(values));widget.set_selected(active);return widget
    def chosen(widget):
        value=widget.get_selected_item();return value.get_string() if value else ''
    def line(label,widget):
        box=Gtk.Box(spacing=10);box.append(Gtk.Label(label=label,xalign=0,hexpand=True,wrap=True));box.append(widget);return box

    class ColumnEditor:
        def __init__(self,name,spec,rows):
            self.name=name;self.spec=spec
            self.widget=Gtk.Expander(label=name+' · '+spec['dtype'])
            self.box=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=8);self.widget.set_child(self.box)
            self.type=drop(['auto','int','float','string','bool','datetime','category'])
            self.box.append(line(tr('Type','Tipo'),self.type))
            self.id=Gtk.CheckButton(label=tr('Identifier: preserve repeated groups','Identificador: conservar grupos repetidos'))
            self.box.append(self.id)
            self.low=Gtk.Entry(text=str(spec.get('low','')));self.high=Gtk.Entry(text=str(spec.get('high','')))
            self.box.append(line(tr('Minimum (numbers/dates)','Mínimo (números/fechas)'),self.low))
            self.box.append(line(tr('Maximum (numbers/dates)','Máximo (números/fechas)'),self.high))
            self.missing=Gtk.SpinButton.new_with_range(0,rows,1);self.missing.set_value(spec['missing'])
            self.box.append(line(tr('Missing cells','Celdas faltantes'),self.missing))
            self.keep=Gtk.CheckButton(label=tr('Keep original text category labels (review privacy)','Conservar etiquetas originales de texto (revisar privacidad)'))
            self.box.append(self.keep)
            self.box.append(Gtk.Label(label=tr('Allowed responses, one per line; blank uses a range or synthetic text','Respuestas permitidas, una por línea; vacío usa rango o texto artificial'),xalign=0,wrap=True))
            self.allowed=Gtk.TextView(monospace=True,wrap_mode=Gtk.WrapMode.WORD_CHAR)
            self.allowed.get_buffer().set_text('\n'.join(str(v) for v in spec.get('values',[])))
            scroll=Gtk.ScrolledWindow(min_content_height=75);scroll.set_child(self.allowed);self.box.append(scroll)
            def identity(*_):
                self.allowed.set_sensitive(not self.id.get_active())
                self.missing.set_sensitive(not self.id.get_active())
            self.id.connect('toggled',identity)
        def value(self):
            buffer=self.allowed.get_buffer();text=buffer.get_text(buffer.get_start_iter(),buffer.get_end_iter(),False)
            edit={'type':chosen(self.type),'id':self.id.get_active(),'preserve_labels':self.keep.get_active()}
            if not self.id.get_active():edit['missing']=self.missing.get_value_as_int()
            # Only changed bounds are overrides: retain inferred discrete domains by default.
            for side,entry in [('low',self.low),('high',self.high)]:
                value=entry.get_text().strip()
                if value and value!=str(self.spec.get(side,'')):edit[side]=value
            original='\n'.join(str(v) for v in self.spec.get('values',[]))
            if not edit['id'] and text.strip():
                if not (edit['preserve_labels'] and text==original):edit['allowed']=text.splitlines()
            elif not edit['id'] and self.spec.get('values') and not text.strip():edit['continuous']=True
            return edit

        def apply(self, edit):
            kinds = ['auto', 'int', 'float', 'string', 'bool', 'datetime', 'category']
            self.type.set_selected(kinds.index(edit.get('type', 'auto')))
            self.id.set_active(edit.get('id', False))
            self.keep.set_active(edit.get('preserve_labels', False))
            self.missing.set_value(edit.get('missing', self.spec['missing']))
            for key, entry in (('low', self.low), ('high', self.high)):
                entry.set_text(str(edit.get(key, self.spec.get(key, ''))))
            values = [] if edit.get('continuous') else edit.get('allowed', self.spec.get('values', []))
            self.allowed.get_buffer().set_text('\n'.join(str(value) for value in values))

    class TableEditor:
        def __init__(self,name,frame):
            from dataset import profile
            self.name=name;self.frame=frame
            self.widget=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=8)
            self.widget.append(Gtk.Label(label=f'{name}: {len(frame)} '+tr('rows','filas'),xalign=0))
            self.columns={}
            specs=[]
            for name in frame:
                try:specs.append(profile(frame[[name]])['columns'][0])
                except ValueError:specs.append({'name':name,'dtype':str(frame[name].dtype),'missing':int(frame[name].isna().sum()),'kind':'unsupported'})
            for spec in specs:
                editor=ColumnEditor(spec['name'],spec,len(frame));self.columns[spec['name']]=editor;self.widget.append(editor.widget)
            self.relations=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=6);self.widget.append(self.relations)
            self.relation_rows=[]
            add=Gtk.Button(label=tr('Add a column relationship','Agregar relación entre columnas'));add.connect('clicked',self.add_relation);self.widget.append(add)
        def add_relation(self,*_):
            box=Gtk.Box(spacing=5);names=list(self.columns)
            left,right=drop(names),drop(names)
            kind=drop([tr('Earlier / less than or equal','Anterior / menor o igual'),tr('Equal','Igual'),tr('Constant per ID','Constante por ID')])
            remove=Gtk.Button(label='−')
            row=(box,left,kind,right);self.relation_rows.append(row)
            for widget in (left,kind,right,remove):box.append(widget)
            def delete(*_):self.relation_rows.remove(row);self.relations.remove(box)
            remove.connect('clicked',delete);self.relations.append(box)
        def values(self):
            edits={name:editor.value() for name,editor in self.columns.items()}
            relations=[]
            for box,left,kind,right in self.relation_rows:
                relation={'kind':['ordered','equal','within'][kind.get_selected()], 'left':chosen(left),'right':chosen(right)}
                if relation['kind']=='within':
                    edits[relation['right']]['id']=True;edits[relation['right']].pop('allowed',None)
                relations.append(relation)
            return edits,relations

    class DatasetEditor:
        def __init__(self):
            self.widget=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=10)
            self.widget.append(Gtk.Label(label=tr('Tables and columns','Tablas y columnas'),css_classes=['title-2'],xalign=0))
            self.tables={};self.table_boxes={};self.link_rows=[];self.revision=0
            self.tables_box=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=8);self.widget.append(self.tables_box)
            self.links_box=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=6);self.widget.append(self.links_box)
            button=Gtk.Button(label=tr('Link two tables','Relacionar dos tablas'));button.connect('clicked',self.add_link);self.widget.append(button)
            self.info=Gtk.Label(wrap=True,xalign=0);self.widget.append(self.info)
        def add(self,name,frame):
            candidate=re.sub('[^A-Za-z0-9_]','_',name)[:24]
            if not candidate or not candidate[0].isalpha():candidate='table_'+candidate[:18]
            base=candidate;i=2
            while candidate in self.tables:candidate=base+'_'+str(i);i+=1
            self.revision+=1
            editor=TableEditor(candidate,frame);self.tables[candidate]=editor
            expander=Gtk.Expander(label=candidate,expanded=True);expander.set_child(editor.widget)
            wrapper=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=4);wrapper.append(expander)
            remove=Gtk.Button(label=tr('Remove table','Quitar tabla'));wrapper.append(remove)
            def delete(*_):
                self.revision+=1
                self.tables.pop(candidate);self.tables_box.remove(wrapper)
                for row in list(self.link_rows):
                    self.links_box.remove(row[0]);self.link_rows.remove(row)
            remove.connect('clicked',delete);self.tables_box.append(wrapper);return candidate
        def clear(self):
            self.revision+=1
            while self.tables_box.get_first_child():self.tables_box.remove(self.tables_box.get_first_child())
            while self.links_box.get_first_child():self.links_box.remove(self.links_box.get_first_child())
            self.tables.clear();self.link_rows.clear()
        def add_link(self,*_):
            if len(self.tables)<2:
                self.info.set_text(tr('Load at least two tables.','Cargá al menos dos tablas.'));return
            names=list(self.tables);box=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=5)
            pt,ct=drop(names),drop(names,1)
            pk,ck=drop(list(self.tables[names[0]].columns)),drop(list(self.tables[names[1]].columns))
            def refresh(table,key):key.set_model(Gtk.StringList.new(list(self.tables[chosen(table)].columns)));key.set_selected(0)
            pt.connect('notify::selected',lambda *_:refresh(pt,pk));ct.connect('notify::selected',lambda *_:refresh(ct,ck))
            box.append(line(tr('Parent table / unique key','Tabla padre / clave única'),pt));box.append(pk)
            box.append(line(tr('Child table / foreign key','Tabla hija / clave relacionada'),ct));box.append(ck)
            row=(box,pt,pk,ct,ck);self.link_rows.append(row)
            remove=Gtk.Button(label=tr('Remove relationship','Quitar relación'))
            remove.connect('clicked',lambda *_:(self.link_rows.remove(row),self.links_box.remove(box)))
            box.append(remove);self.links_box.append(box)
        def values(self):
            tables={name:editor.frame for name,editor in self.tables.items()};edits={};relations={}
            for name,editor in self.tables.items():edits[name],relations[name]=editor.values()
            links=[]
            for box,pt,pk,ct,ck in self.link_rows:
                links.append({'parent_table':chosen(pt),'parent_key':chosen(pk),'child_table':chosen(ct),'child_key':chosen(ck)})
            return tables,edits,relations,links
        def apply_rules(self, preset):
            def select(widget, value):
                model = widget.get_model()
                for index in range(model.get_n_items()):
                    if model.get_item(index).get_string() == value:
                        widget.set_selected(index)
                        return
                raise ValueError('Unknown rule selection')
            for name, editor in self.tables.items():
                for column, control in editor.columns.items():
                    control.apply(preset['edits'].get(name, {}).get(column, {}))
                for row in list(editor.relation_rows):
                    editor.relations.remove(row[0])
                editor.relation_rows.clear()
                for relation in preset['relations'].get(name, []):
                    editor.add_relation()
                    _, left, kind, right = editor.relation_rows[-1]
                    select(left, relation['left'])
                    kind.set_selected(['ordered', 'equal', 'within'].index(relation['kind']))
                    select(right, relation['right'])
            for row in list(self.link_rows):
                self.links_box.remove(row[0])
            self.link_rows.clear()
            for relation in preset['links']:
                self.add_link()
                _, parent, parent_key, child, child_key = self.link_rows[-1]
                select(parent, relation['parent_table'])
                select(child, relation['child_table'])
                select(parent_key, relation['parent_key'])
                select(child_key, relation['child_key'])
            self.revision += 1

        def signature(self):
            import json
            tables,edits,relations,links=self.values()
            return json.dumps({'revision':self.revision,'tables':list(tables),'edits':edits,'relations':relations,'links':links},sort_keys=True)

    class BackupSelections:
        def __init__(self):
            self.widget=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=8)
            self.files_box=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=4);self.widget.append(self.files_box)
            self.env_box=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=4);self.widget.append(self.env_box)
            self.files={};self.envs={};self.loaded_files=False;self.loaded_envs=False
        def inventory(self,inv,wanted=None):
            from backup import file_groups
            while self.files_box.get_first_child():self.files_box.remove(self.files_box.get_first_child())
            self.files={};self.loaded_files=True
            for name,paths in file_groups(inv).items():
                wrapper=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=3)
                head=Gtk.CheckButton(label=name,active=all(wanted is None or p in wanted for p in paths));wrapper.append(head)
                expander=Gtk.Expander(label=str(len(paths))+' '+tr('files','archivos'));wrapper.append(expander)
                children=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=2);expander.set_child(children)
                checks=[]
                for path in paths:
                    check=Gtk.CheckButton(label=path,active=wanted is None or path in wanted)
                    self.files[path]=check;checks.append(check);children.append(check)
                head.connect('toggled',lambda check,rows=checks:[row.set_active(check.get_active()) for row in rows])
                self.files_box.append(wrapper)
        def environments(self,rows,wanted=None):
            while self.env_box.get_first_child():self.env_box.remove(self.env_box.get_first_child())
            self.envs={};self.loaded_envs=True
            for row in rows:
                check=Gtk.CheckButton(label=row['name']+' · '+row['prefix'],active=row['available'] and (wanted is None or row['prefix'] in wanted),sensitive=row['available'])
                self.envs[row['prefix']]=check;self.env_box.append(check)
                expander=Gtk.Expander(label=tr('Packages','Paquetes'))
                text='\n'.join(p['name']+' '+p['version'] for p in row.get('packages',[]))
                label=Gtk.Label(label=text or tr('No package details available','Sin detalles de paquetes'),selectable=True,xalign=0,wrap=True)
                expander.set_child(label);self.env_box.append(expander)
        def paths(self):return [name for name,check in self.files.items() if check.get_active()] if self.loaded_files else None
        def environments_selected(self):return [name for name,check in self.envs.items() if check.get_active()] if self.loaded_envs else None

    class RestoreChoices:
        def __init__(self,plan):
            self.widget=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=6);self.choices={}
            labels={'new':tr('New','Nuevo'),'identical':tr('Identical','Igual'),'different':tr('Different','Diferente'),
                    'conflict-merge-existing-gpg':tr('Merge with your existing GPG keyring',
                                                     'Combinar con tu llavero GPG existente')}
            for item in plan:
                text=item['path']+' · '+labels.get(item['action'],labels.get(item['state'],item['state']))
                if item.get('sensitive'):text+=' · '+tr('content hidden','contenido oculto')
                if item['action'] in ('conflict','create'):
                    choice=drop([tr('Keep local file / skip','Conservar archivo local / omitir'),
                                 tr('Restore new file','Restaurar archivo nuevo') if item['action']=='create' else tr('Replace, preserving previous copy','Reemplazar conservando copia anterior')])
                    choice.set_selected(1 if item['action']=='create' else 0)
                    self.choices[item['path']]=choice;self.widget.append(line(text,choice))
                else:self.widget.append(Gtk.Label(label=text,xalign=0,wrap=True,selectable=True))
        def decisions(self):return {path:'replace' if choice.get_selected()==1 else 'keep' for path,choice in self.choices.items()}

    return DatasetEditor,BackupSelections,RestoreChoices
