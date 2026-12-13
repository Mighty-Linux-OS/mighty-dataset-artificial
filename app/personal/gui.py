#!/usr/bin/python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Native GNOME windows for the user backup and synthetic-data engines."""
import argparse
import json
import locale
from pathlib import Path
from tarfile import ReadError
import threading


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', action='version', version='Mighty Personal Tools '+Path(__file__).with_name('VERSION').read_text().strip())
    parser.add_argument('tool', choices=['backup', 'mock'])
    parser.add_argument('--language', choices=['en', 'es'])
    parser.add_argument('--preview', action='store_true', help='Build the UI without reading or changing user files')
    parser.add_argument('--smoke-test', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.smoke_test and not args.preview: parser.error('--smoke-test requires --preview')
    es = (args.language or (locale.getlocale()[0] or 'en'))[:2] == 'es'
    def tr(en, spanish): return spanish if es else en
    import gi
    gi.require_version('Gtk', '4.0');gi.require_version('Adw', '1')
    from gi.repository import Adw, Gtk, Gio, GLib, Gdk, Pango
    if not Gtk.init_check() or Gdk.Display.get_default() is None:
        raise RuntimeError("No graphical display available; use the documented CLI commands")

    from gtk_editors import attach_editors
    DatasetEditor,BackupSelections,RestoreChoices=attach_editors(Gtk,tr)

    class Window(Adw.ApplicationWindow):
        def __init__(self, app):
            self.backup = args.tool == 'backup'
            title = tr('Personal environment', 'Entorno personal') if self.backup else tr('Synthetic dataset', 'Dataset artificial')
            super().__init__(application=app, title=title)
            self.set_icon_name('mighty-personal' if self.backup else 'mighty-synthetic')
            self.set_default_size(740 if self.backup else 1000, 640);self.busy = False;self.schema = None;self.signature = None;self.review = None
            self.cancel_event = threading.Event()
            self.connect('close-request', self.close_requested)
            outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL);header = Adw.HeaderBar();outer.append(header)
            if self.backup:
                menu = Gio.Menu()
                for name, label, callback in (
                    ('help', tr('User guide', 'Manual de uso'), self.show_help),
                    ('about', tr('About Personal Environment', 'Acerca de Entorno personal'), self.show_about),
                    ('close', tr('Quit', 'Salir'), lambda *_: self.close()),
                ):
                    action = Gio.SimpleAction.new(name, None)
                    action.connect('activate', callback)
                    self.add_action(action)
                    menu.append(label, 'win.' + name)
                menu_button = Gtk.MenuButton(icon_name='open-menu-symbolic', menu_model=menu,
                                            tooltip_text=tr('Main menu', 'Menú principal'))
                header.pack_end(menu_button)
            else:
                help_button=Gtk.Button(icon_name='help-browser-symbolic',tooltip_text=tr('User guide','Manual de uso'))
                help_button.connect('clicked',self.show_help);header.pack_end(help_button)
                about_button=Gtk.Button(icon_name='help-about-symbolic',tooltip_text=tr('About','Acerca de'))
                about_button.connect('clicked',self.show_about);header.pack_end(about_button)
            self.controls = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
            for side in ('top','bottom','start','end'):getattr(self.controls,'set_margin_'+side)(24)
            content = (Adw.Clamp(maximum_size=880, tightening_threshold=680, child=self.controls)
                       if self.backup else self.controls)
            scroll = Gtk.ScrolledWindow(vexpand=True);scroll.set_child(content);outer.append(scroll);self.set_content(outer)
            app_icon = Gtk.Image.new_from_icon_name('mighty-personal' if self.backup else 'mighty-synthetic')
            app_icon.set_pixel_size(48)
            identity = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=16)
            identity.append(app_icon)
            identity.append(Gtk.Label(label=title, css_classes=['title-1'], xalign=0, wrap=True))
            self.controls.append(identity)
            if args.preview:
                intro = tr('Preview: file operations disabled.', 'Vista previa: operaciones de archivos deshabilitadas.')
            elif self.backup:
                intro = tr('Back up your keys and settings in a single encrypted file.',
                           'Guardá tus claves y configuraciones en un solo archivo cifrado.')
            else:
                intro = tr('Local tools. Nothing is uploaded or changed until you choose an action.',
                           'Herramientas locales. Nada se envía ni se cambia hasta que elegís una acción.')
            self.controls.append(Gtk.Label(label=intro, wrap=True, xalign=0))
            self.output = Gtk.TextView(editable=False, cursor_visible=False, monospace=True, wrap_mode=Gtk.WrapMode.WORD_CHAR)
            self.buffer = self.output.get_buffer()
            self.status = Gtk.Label(wrap=True, xalign=0, selectable=True)
            self.status.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
            if self.backup:self.backup_controls()
            else:self.mock_controls()
            if not self.backup:
                self.button(tr('Help and terminal commands','Ayuda y comandos de terminal'),self.show_help)
            self.cancel_job = Gtk.Button(label=tr('Cancel after the current step', 'Cancelar al terminar el paso actual'), visible=False)
            self.cancel_job.connect('clicked', lambda *_: self.cancel_event.set())
            outer.append(self.cancel_job)
            feedback = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
            for side in ('top', 'bottom', 'start', 'end'):
                getattr(feedback, 'set_margin_' + side)(12)
            self.spinner = Gtk.Spinner(visible=False)
            self.status.set_hexpand(True)
            feedback.append(self.spinner)
            feedback.append(self.status)
            outer.append(feedback)
            detail = Gtk.ScrolledWindow(min_content_height=200,vexpand=True);detail.set_child(self.output)
            details = Gtk.Expander(label=tr('Details and report', 'Detalles e informe'), expanded=False)
            details.set_child(detail);self.controls.append(details)
            self.details = details

        def show_help(self,*_):
            name=('backup-guide-' if self.backup else 'help-')+('es' if es else 'en')+'.txt'
            path=Path(__file__).with_name(name)
            dialog=Gtk.Window(title=tr('User guide','Manual de uso'),transient_for=self,modal=True,default_width=680,default_height=640)
            box=Gtk.Box(orientation=Gtk.Orientation.VERTICAL);box.append(Adw.HeaderBar());dialog.set_child(box)
            view=Gtk.TextView(editable=False,cursor_visible=False,wrap_mode=Gtk.WrapMode.WORD_CHAR,
                              left_margin=24,right_margin=24,top_margin=18,bottom_margin=18)
            try:view.get_buffer().set_text(path.read_text())
            except OSError:view.get_buffer().set_text(tr('Guide file is missing.','Falta el archivo de ayuda.'))
            scroll=Gtk.ScrolledWindow(vexpand=True);scroll.set_child(view);box.append(scroll);dialog.present()

        def show_about(self,*_):
            about=Adw.AboutWindow(transient_for=self,modal=True,
                application_name='Mighty Personal Environment' if self.backup else 'Mighty Synthetic Data',
                application_icon='mighty-personal' if self.backup else 'mighty-synthetic',
                version=Path(__file__).with_name('VERSION').read_text().strip(),
                developer_name='Mighty contributors',license_type=Gtk.License.GPL_3_0,
                comments=tr('Local tools developed for Mighty. No cloud account required.',
                            'Herramientas locales desarrolladas para Mighty. Sin cuenta en la nube.'))
            about.present()

        def entry(self, title, text='', password=False):
            self.controls.append(Gtk.Label(label=title,xalign=0,wrap=True))
            widget = Gtk.PasswordEntry(show_peek_icon=True) if password else Gtk.Entry()
            widget.set_text(text)
            widget.update_property([Gtk.AccessibleProperty.LABEL], [title])
            self.controls.append(widget)
            return widget

        def button(self, label, callback):
            button = Gtk.Button(label=label);button.connect('clicked', callback)
            self.controls.append(button);return button

        def chooser(self, entry, folder=False, save=False, relative=False):
            action = Gtk.FileChooserAction.SELECT_FOLDER if folder else Gtk.FileChooserAction.SAVE if save else Gtk.FileChooserAction.OPEN
            dialog = Gtk.FileChooserNative.new(tr('Choose location','Elegir ubicación'),self,action,tr('Select','Elegir'),tr('Cancel','Cancelar'))
            def response(dlg,code):
                if code == Gtk.ResponseType.ACCEPT and dlg.get_file():
                    value = dlg.get_file().get_path() or ''
                    if relative:
                        try:value = str(Path(value).relative_to(Path.home()))
                        except ValueError:
                            self.status.set_text(tr('Choose a folder inside your home.', 'Elegí una carpeta dentro de tu carpeta personal.'))
                            dlg.destroy()
                            return
                    entry.set_text(value)
                dlg.destroy()
            dialog.connect('response',response);dialog.show()

        def close_requested(self, *_):
            if not self.busy:
                return False
            dialog = Adw.MessageDialog.new(self,
                tr('An operation is running', 'Hay una operación en curso'),
                tr('Wait for completion or request cancellation at the next safe step. The window stays open to show the result.',
                   'Esperá a que termine o solicitá cancelar en el próximo paso seguro. La ventana sigue abierta para mostrar el resultado.'))
            dialog.add_response('wait', tr('Keep working', 'Seguir trabajando'))
            dialog.add_response('cancel', tr('Request cancellation', 'Solicitar cancelación'))
            dialog.set_close_response('wait')
            dialog.connect('response', lambda _, answer: self.cancel_event.set() if answer == 'cancel' else None)
            dialog.present()
            return True

        def progress(self, phase):
            labels = {
                'inventory': ('Reviewing selected files…', 'Revisando archivos seleccionados…'),
                'archive': ('Preparing the backup…', 'Preparando el respaldo…'),
                'encrypt': ('Encrypting the backup…', 'Cifrando el respaldo…'),
                'publish': ('Saving the encrypted backup…', 'Guardando el respaldo cifrado…'),
                'decrypt': ('Opening the encrypted backup…', 'Abriendo el respaldo cifrado…'),
                'verify': ('Checking backup integrity…', 'Comprobando integridad del respaldo…'),
                'restore-files': ('Restoring files and saving recovery copies…', 'Restaurando archivos y guardando copias de recuperación…'),
                'gpg': ('Importing GPG keys…', 'Importando claves GPG…'),
                'gnome': ('Recovering desktop settings…', 'Recuperando ajustes del escritorio…'),
                'conda': ('Processing Conda recipes…', 'Procesando recetas Conda…'),
                'synthetic-import': ('Reading the local dataset…', 'Leyendo el dataset local…'),
                'synthetic-profile': ('Profiling variables…', 'Perfilando variables…'),
                'synthetic-fit': ('Fitting the selected model…', 'Ajustando el modelo seleccionado…'),
                'synthetic-sample': ('Generating candidate records…', 'Generando registros candidatos…'),
                'synthetic-quality': ('Comparing statistical properties…', 'Comparando propiedades estadísticas…'),
                'synthetic-privacy': ('Measuring empirical privacy risk…', 'Midiendo el riesgo empírico de privacidad…'),
                'synthetic-utility': ('Evaluating on held-out real records…', 'Evaluando sobre registros reales reservados…'),
                'synthetic-errors': ('Injecting data errors…', 'Introduciendo errores de datos…'),
                'synthetic-benchmark': ('Running an engine comparison…', 'Comparando motores…'),
                'synthetic-simulation': ('Running a simulation scenario…', 'Ejecutando un escenario de simulación…'),
                'synthetic-report': ('Preparing the quality report…', 'Preparando el informe de calidad…'),
                'synthetic-export': ('Writing the output file…', 'Escribiendo el archivo de salida…'),
                'undo': ('Recovering previous files…', 'Recuperando archivos anteriores…'),
            }
            if phase in labels:
                self.status.set_text(tr(*labels[phase]))
            return False

        def result_summary(self, result):
            if not isinstance(result, dict):
                return tr('Completed.', 'Completado.')
            if result.get('recovery_record') and not result.get('applied'):
                count = result.get('files', 0)
                return tr(f'Recovery review ready · {count} files. Review external steps in Details.', f'Revisión de recuperación lista · {count} archivos. Revisá los pasos externos en Detalles.')
            if result.get('recovery_record'):
                return tr('Completed. Recovery record saved at ', 'Completado. Registro de recuperación en ') + result['recovery_record']
            if 'output' in result:
                return tr('Encrypted backup saved at ', 'Respaldo cifrado guardado en ') + str(result['output'])
            if isinstance(result.get('files'), dict):
                counts = len(result['files'])
                size = result.get('bytes', 0) / (1024 * 1024)
                return tr(f'{counts} files selected for review · {size:.1f} MiB before encryption. Keys and Conda recipes are counted during export.',
                          f'{counts} archivos para revisar · {size:.1f} MiB antes del cifrado. Las claves y recetas Conda se contabilizan al exportar.')
            if 'plan' in result:
                counts = {state: sum(item['state'] == state for item in result['plan']) for state in ('new', 'identical', 'different')}
                return tr(f"Review ready · {counts['new']} new · {counts['identical']} identical · {counts['different']} different. Review generated keys/settings below as well.",
                          f"Revisión lista · {counts['new']} nuevos · {counts['identical']} iguales · {counts['different']} diferentes. Revisá también las claves y ajustes generados de abajo.")
            return tr('Completed. Open Details to see the report.', 'Completado. Abrí Detalles para ver el informe.')

        def worker(self, operation, done=None, show=True):
            if self.busy:return
            if args.preview:
                self.status.set_text(tr('Disabled in preview.','Deshabilitado en vista previa.'));return
            self.cancel_event.clear()
            self.cancel_job.set_visible(True)
            self.busy=True;self.spinner.set_visible(True);self.spinner.start()
            self.controls.set_sensitive(False)
            self.status.set_text(tr('Working…', 'Procesando…'))
            def finish(result,error):
                self.cancel_job.set_visible(False)
                self.busy=False;self.controls.set_sensitive(True);self.spinner.stop();self.spinner.set_visible(False)
                if error:
                    from operations import Cancelled
                    backup_read_errors = backup_decrypt_errors = ()
                    if self.backup:
                        from backup import BackupReadError, BackupDecryptError
                        backup_read_errors = (BackupReadError,)
                        backup_decrypt_errors = (BackupDecryptError,)
                    if 'recovery record' in str(error):
                        message = tr('Restoration stopped. Open Details for the recovery record and review completed steps.',
                                     'La restauración se detuvo. Abrí Detalles para encontrar el registro de recuperación y revisar los pasos completados.')
                    elif isinstance(error, Cancelled):
                        message = tr('Cancelled at a safe checkpoint.', 'Cancelado en un punto seguro.')
                    elif isinstance(error, backup_read_errors):
                        message = tr('Could not read the backup. Select the file again. If it is in a shared folder, copy it to your home folder and retry.',
                                     'No se pudo leer el respaldo. Volvé a elegir el archivo. Si está en una carpeta compartida, copialo a tu carpeta personal y reintentá.')
                    elif isinstance(error, backup_decrypt_errors):
                        message = tr('Could not decrypt the backup. Check the backup password. If you opened it from a shared folder, try a local copy.',
                                     'No se pudo descifrar el respaldo. Revisá la contraseña. Si lo abriste desde una carpeta compartida, probá con una copia local.')
                    elif self.backup and isinstance(error, ReadError):
                        message = tr('The decrypted file is not a readable Mighty archive.',
                                     'El archivo descifrado no se puede leer como respaldo de Mighty.')
                    else:
                        message = tr('The operation could not finish. Open Details to review the cause.',
                                     'La operación no pudo terminar. Abrí Detalles para revisar la causa.')
                    self.status.set_text(message)
                    self.buffer.set_text(str(error))
                    self.details.set_expanded(True)
                    if self.backup:self.clear_passwords()
                else:
                    self.status.set_text(tr('Completed with omissions: review the list.','Completado con omisiones: revisá la lista.') if isinstance(result,dict) and result.get('skipped') else self.result_summary(result))
                    if show:self.buffer.set_text(json.dumps(result,ensure_ascii=False,indent=2))
                    if done:done(result)
                return False
            def run():
                try:
                    from operations import job
                    with job(self.cancel_event, lambda phase: GLib.idle_add(self.progress, phase)):
                        result = operation()
                    error = None
                except Exception as exc:result=None;error=exc
                GLib.idle_add(finish,result,error)
            threading.Thread(target=run,daemon=False).start()

        def categories(self):return [name for name,check in self.checks.items() if check.get_active()]
        def extra_paths(self):return [x.strip() for x in self.extra.get_text().split(',') if x.strip()]

        def backup_controls(self):
            from backup import CATEGORIES, load_selection, conda_command
            self.export_selection = BackupSelections()
            self.saved_selection = None
            self.backup_action = None
            self.conda_available = args.preview or conda_command(Path.home()) is not None
            main_controls = self.controls
            self.backup_flow = Gtk.Stack(transition_type=Gtk.StackTransitionType.CROSSFADE)
            main_controls.append(self.backup_flow)
            choose = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=14)
            configure = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
            review = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
            self.backup_flow.add_titled(choose, 'choose', tr('1 · Choose a task', '1 · Elegí una tarea'))
            self.backup_flow.add_titled(configure, 'configure', tr('2 · Files and settings', '2 · Archivos y ajustes'))
            self.backup_flow.add_titled(review, 'review', tr('3 · Review and apply', '3 · Revisá y aplicá'))
            self.controls = choose
            tasks = Gtk.ListBox(selection_mode=Gtk.SelectionMode.NONE, css_classes=['boxed-list'])
            for operation, title, subtitle, icon in (
                ('export', tr('Create a backup', 'Crear un respaldo'),
                 tr('Choose what to include and where to save it.', 'Elegí qué incluir y dónde guardarlo.'),
                 'document-save-symbolic'),
                ('restore', tr('Restore a backup', 'Restaurar un respaldo'),
                 tr('Open a backup and review what to recover.', 'Abrí un respaldo y revisá qué querés recuperar.'),
                 'document-open-symbolic'),
            ):
                row = Adw.ActionRow(title=title, subtitle=subtitle, use_markup=False, activatable=True)
                row.add_prefix(Gtk.Image.new_from_icon_name(icon))
                row.add_suffix(Gtk.Image.new_from_icon_name('go-next-symbolic'))
                row.connect('activated', lambda _row, action=operation: self.select_backup_action(action))
                tasks.append(row)
            self.controls.append(tasks)

            self.controls = configure
            self.operation_title = Gtk.Label(xalign=0, css_classes=['title-2'])
            self.controls.append(self.operation_title)
            back = self.button(tr('Back to tasks', 'Volver a las tareas'), lambda *_: self.backup_flow.set_visible_child_name('choose'))
            back.set_halign(Gtk.Align.START)
            self.file = self.entry(tr('Encrypted backup file (.tar.gpg)', 'Archivo de respaldo cifrado (.tar.gpg)'))
            self.choose_backup_file = self.button(tr('Choose file…', 'Elegir archivo…'), lambda *_: self.chooser(self.file, save=self.backup_action == 'export'))
            self.password = self.entry(tr('Backup password', 'Contraseña del respaldo'), password=True)
            self.export_options = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
            self.controls.append(self.export_options)
            self.controls = self.export_options
            self.repeat = self.entry(tr('Repeat password', 'Repetir contraseña'), password=True)
            self.remember = Gtk.CheckButton(label=tr('Remember selected settings and paths', 'Recordar configuraciones y rutas seleccionadas'))
            self.controls.append(self.remember)
            self.controls = configure

            selection_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
            self.selection_expander = Gtk.Expander(label=tr('Settings, keys, fonts and Conda', 'Configuraciones, claves, fuentes y Conda'))
            self.selection_expander.set_child(selection_box)
            self.controls.append(self.selection_expander)
            self.controls = selection_box
            labels = {'ssh': ('SSH keys and configuration', 'Claves y configuración SSH'),
                      'gpg-pass': ('GPG keys and pass store', 'Claves GPG y almacén pass'),
                      'conda': ('Conda environment recipes (including pip)', 'Recetas de entornos Conda (incluido pip)'),
                      'config': ('App settings, Bash, Git, tmux and nano', 'Configuración de apps, Bash, Git, tmux y nano'),
                      'fonts': ('Personal fonts', 'Fuentes personales'),
                      'gnome': ('Desktop settings · GNOME / Cinnamon', 'Ajustes de escritorio · GNOME / Cinnamon')}
            self.checks = {}
            for name in CATEGORIES:
                check = Gtk.CheckButton(label=tr(*labels[name]), active=True)
                self.checks[name] = check
                self.controls.append(check)
                check.connect('toggled', self.invalidate_export)
            self.export_paths = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
            self.controls.append(self.export_paths)
            self.controls = self.export_paths
            self.extra = self.entry(tr('Additional .config paths, comma separated', 'Rutas adicionales de .config, separadas por comas'))
            self.extra.connect('changed', self.invalidate_export)
            self.pin_paths = self.entry(tr('Folders for Files pins, relative to home', 'Carpetas para pines de Files, relativas a tu carpeta personal'))
            self.pin_paths.connect('changed', self.invalidate_export)
            self.button(tr('Choose a folder for pins…', 'Elegir una carpeta para pines…'), lambda *_: self.chooser(self.pin_paths, folder=True, relative=True))

            self.controls = configure
            self.restore_options = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
            self.controls.append(self.restore_options)
            self.controls = self.restore_options
            self.overwrite = Gtk.CheckButton(label=tr('Allow merging keys into an existing GPG home', 'Permitir combinar claves con un directorio GPG existente'))
            self.gnome = Gtk.CheckButton(label=tr('Apply compatible desktop settings to this session', 'Aplicar ajustes de escritorio compatibles a esta sesión'))
            self.apply_pins = Gtk.CheckButton(label=tr('Restore Files pins on existing folders', 'Restaurar pines de Files en carpetas existentes'))
            for control in (self.overwrite, self.gnome, self.apply_pins):
                self.controls.append(control)
            self.button(tr('Test temporary recovery', 'Probar recuperación temporal'), self.trial)
            self.controls = configure
            self.review_button = self.button(tr('Review selected content', 'Revisar contenido seleccionado'), lambda *_: self.inventory() if self.backup_action == 'export' else self.plan_restore())
            self.review_button.add_css_class('suggested-action')

            self.controls = review
            self.controls.append(Gtk.Label(label=tr('3 · Review and apply', '3 · Revisá y aplicá'), xalign=0, css_classes=['title-2']))
            back = self.button(tr('Back to files and settings', 'Volver a archivos y ajustes'), lambda *_: self.backup_flow.set_visible_child_name('configure'))
            back.set_halign(Gtk.Align.START)
            self.review_summary = Gtk.Label(wrap=True, xalign=0, selectable=True)
            self.controls.append(self.review_summary)
            self.backup_review = Gtk.Stack()
            self.controls.append(self.backup_review)
            export_page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
            restore_page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
            self.backup_review.add_named(export_page, 'export')
            self.backup_review.add_named(restore_page, 'restore')
            self.controls = export_page
            self.controls.append(self.export_selection.widget)
            self.button(tr('Refresh Conda environments', 'Actualizar entornos Conda'), self.list_environments)
            self.button(tr('Export encrypted backup', 'Exportar respaldo cifrado'), self.export).add_css_class('suggested-action')
            self.saved_location = None
            self.open_backup = self.button(tr('Open backup folder', 'Abrir carpeta del respaldo'), self.open_backup_folder)
            self.open_backup.set_visible(False)
            self.controls = restore_page
            self.restore_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
            self.controls.append(self.restore_box)
            self.restore_choices = None
            self.button(tr('Restore reviewed selection…', 'Restaurar selección revisada…'), self.restore).add_css_class('suggested-action')
            self.controls.append(Gtk.Label(label=tr('Conda recipes are saved for you to review and recreate each environment.', 'Las recetas Conda se guardan para que las revises y recrees cada entorno.'), wrap=True, xalign=0))
            advanced = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
            expander = Gtk.Expander(label=tr('Recovery and Conda tools', 'Herramientas de recuperación y Conda'))
            expander.set_child(advanced)
            self.controls.append(expander)
            self.controls = advanced
            self.recovery = self.entry(tr('Recovery record (record.json)', 'Registro de recuperación (record.json)'))
            self.button(tr('Choose recovery record…', 'Elegir registro de recuperación…'), lambda *_: self.chooser(self.recovery))
            self.button(tr('Review previous files', 'Revisar archivos anteriores'), self.review_undo)
            self.button(tr('Undo reviewed file changes…', 'Deshacer cambios de archivos revisados…'), self.apply_undo)
            self.undo_review = None
            self.recipe = self.entry(tr('Restored environment.yml or portable.yml', 'environment.yml o portable.yml restaurado'))
            self.button(tr('Choose recipe…', 'Elegir receta…'), lambda *_: self.chooser(self.recipe))
            self.allow_local_paths = Gtk.CheckButton(label=tr('I reviewed and remapped local paths in this recipe', 'Revisé y adapté las rutas locales de esta receta'))
            self.controls.append(self.allow_local_paths)
            self.envname = self.entry(tr('New Conda environment name', 'Nombre del nuevo entorno Conda'))
            self.button(tr('Create Conda environment…', 'Crear entorno Conda…'), self.conda_create)
            self.controls = main_controls
            if not args.preview:
                try:
                    self.saved_selection = load_selection(Path.home())
                except (OSError, ValueError, KeyError):
                    self.status.set_text(tr('Review a new inventory to choose your settings.', 'Revisá un inventario nuevo para elegir tus configuraciones.'))
                if self.saved_selection:
                    for name, check in self.checks.items():
                        check.set_active(name in self.saved_selection['categories'])
                    self.extra.set_text(', '.join(self.saved_selection.get('extra', [])))
                    self.remember.set_active(True)
                    self.pin_paths.set_text(', '.join(self.saved_selection.get('pin_folders', [])))

        def select_backup_action(self, action):
            self.backup_action = action
            self.review = None
            self.saved_location = None
            self.open_backup.set_visible(False)
            self.clear_passwords()
            self.file.set_text('')
            self.status.set_text('')
            self.buffer.set_text('')
            self.export_options.set_visible(action == 'export')
            self.export_paths.set_visible(action == 'export')
            self.restore_options.set_visible(action == 'restore')
            self.checks['conda'].set_sensitive(action == 'restore' or self.conda_available)
            if not self.conda_available:
                self.checks['conda'].set_active(action == 'restore')
                self.checks['conda'].set_tooltip_text(tr('Conda is required to export environment recipes. Restored recipes can be saved before installing Conda.', 'Conda es necesario para exportar recetas. Podés guardar recetas restauradas antes de instalar Conda.'))
            self.backup_review.set_visible_child_name(action)
            self.operation_title.set_text(tr('2 · Create a backup', '2 · Crear un respaldo') if action == 'export' else tr('2 · Open a backup', '2 · Abrir un respaldo'))
            self.choose_backup_file.set_label(tr('Choose export destination…', 'Elegir destino de exportación…') if action == 'export' else tr('Choose existing backup…', 'Elegir respaldo existente…'))
            self.backup_flow.set_visible_child_name('configure')
            self.file.grab_focus()

        def open_backup_folder(self, *_):
            if self.saved_location:
                try:
                    Gio.AppInfo.launch_default_for_uri(self.saved_location.as_uri(), None)
                except GLib.Error:
                    self.status.set_text(tr('Open the saved path in Files.', 'Abrí la ruta guardada en Archivos.'))


        def invalidate_export(self,*_):
            self.review=None;self.export_selection.loaded_files=False;self.export_selection.loaded_envs=False

        def list_environments(self,*_):
            from backup import conda_environments
            wanted=self.saved_selection.get('conda_envs') if self.saved_selection else None
            def done(rows):
                self.export_selection.environments(rows, wanted)
                self.connect_export_summary()
            self.worker(lambda:conda_environments(Path.home()), done)


        def inventory(self,*_):
            from backup import inventory, conda_environments
            cats,extra=self.categories(),self.extra_paths()
            wanted=self.saved_selection.get('paths') if self.saved_selection else None
            wanted_envs = self.saved_selection.get('conda_envs') if self.saved_selection else None
            def operation():
                result = inventory(Path.home(), cats, extra)
                result['environments'] = conda_environments(Path.home()) if 'conda' in cats else []
                return result
            def done(result):
                self.export_selection.inventory(result, wanted)
                self.export_selection.environments(result['environments'], wanted_envs)
                self.connect_export_summary()
                self.backup_review.set_visible_child_name('export')
                self.backup_flow.set_visible_child_name('review')
            self.worker(operation, done)

        def connect_export_summary(self):
            for check in [*self.export_selection.files.values(), *self.export_selection.envs.values()]:
                check.connect('toggled', self.update_export_summary)
            self.update_export_summary()

        def update_export_summary(self, *_):
            files = len(self.export_selection.paths() or [])
            environments = len(self.export_selection.environments_selected() or [])
            self.review_summary.set_text(tr(
                f'{files} files and {environments} Conda environments selected. Review the groups below. GPG keys and desktop settings are prepared during export.',
                f'{files} archivos y {environments} entornos Conda seleccionados. Revisá los grupos de abajo. Las claves GPG y ajustes del escritorio se preparan al exportar.')
                + '\n' + tr('Destination · ', 'Destino · ') + self.file.get_text())

        def export(self,*_):
            from backup import export_backup
            if self.password.get_text()!=self.repeat.get_text():
                self.status.set_text(tr('Passwords differ.','Las contraseñas no coinciden.'));return
            path,password,cats,extra=self.file.get_text(),self.password.get_text(),self.categories(),self.extra_paths()
            if not path:self.status.set_text(tr('Choose an output file.','Elegí un archivo de salida.'));return
            if not self.export_selection.loaded_files or ('conda' in cats and not self.export_selection.loaded_envs):
                self.status.set_text(tr('Review files and, if selected, Conda environments before exporting.','Revisá archivos y, si está seleccionado, entornos Conda antes de exportar.'));return
            paths,envs=self.export_selection.paths(),self.export_selection.environments_selected()
            pin_folders = [value.strip() for value in self.pin_paths.get_text().split(',') if value.strip()]
            remember=self.remember.get_active()
            def done(result):
                self.clear_passwords()
                self.saved_location = Path(result['output']).resolve().parent
                self.open_backup.set_visible(True)
                if remember:
                    from backup import save_selection
                    try:self.saved_selection=save_selection(Path.home(),cats,paths,extra,envs,pin_folders)
                    except (OSError,ValueError):self.status.set_text(tr('Backup complete; selection could not be remembered.','Respaldo completado; no se pudo recordar la selección.'))
            self.worker(lambda:export_backup(Path.home(),path,password,cats,extra,paths,envs,pin_folders),done)

        def clear_passwords(self):self.password.set_text('');self.repeat.set_text('')

        def restore_signature(self):
            return (self.file.get_text(),tuple(self.categories()),self.overwrite.get_active(),self.gnome.get_active(),self.apply_pins.get_active())

        def trial(self,*_):
            from backup import trial_backup
            source,password=self.file.get_text(),self.password.get_text()
            if not source:
                self.status.set_text(tr('Choose an existing backup.','Elegí un respaldo existente.'));return
            def done(result):
                self.clear_passwords()
                self.status.set_text(tr('Temporary recovery passed and was removed. No keys were imported or environments created. Key usability and package availability remain untested.',
                    'La recuperación temporal pasó y se eliminó. No se importaron claves ni se crearon entornos. No comprueba que las claves sean utilizables ni que los paquetes sigan disponibles.'))
            self.worker(lambda:trial_backup(source,password),done)

        def plan_restore(self,*_):
            from backup import restore_backup
            signature=self.restore_signature();password=self.password.get_text()
            def done(result):
                self.review=(signature,result)
                while self.restore_box.get_first_child():self.restore_box.remove(self.restore_box.get_first_child())
                self.restore_choices=RestoreChoices(result['plan']);self.restore_box.append(self.restore_choices.widget)
                self.review_summary.set_text(self.result_summary(result))
                self.backup_review.set_visible_child_name('restore')
                self.backup_flow.set_visible_child_name('review')
            self.worker(lambda:restore_backup(signature[0],Path.home(),password,signature[1]),done)

        def confirm(self,title,message,callback):
            dialog=Adw.MessageDialog.new(self,title,message)
            dialog.add_response('cancel',tr('Cancel','Cancelar'));dialog.add_response('apply',tr('Continue','Continuar'))
            dialog.set_close_response('cancel');dialog.set_response_appearance('apply',Adw.ResponseAppearance.DESTRUCTIVE)
            dialog.connect('response',lambda _,response:callback() if response=='apply' else None);dialog.present()

        def restore(self,*_):
            if not self.review or self.review[0]!=self.restore_signature():
                self.status.set_text(tr('Review this exact selection first.','Primero revisá esta misma selección.'));return
            signature=self.restore_signature();password=self.password.get_text()
            decisions=self.restore_choices.decisions();token=self.review[1]['review_token']
            from backup import restore_backup
            self.confirm(tr('Restore your environment?','¿Restaurar tu entorno?'),
                tr('This writes selected files and may import private GPG keys. Conda recipes are saved, not executed. Choose keep/replace for each differing file. Private-key content is never shown.',
                   'Se escribirán los archivos seleccionados y podrán importarse claves GPG privadas. Las recetas Conda se guardan, no se ejecutan. Elegí conservar o reemplazar cada archivo diferente. Nunca se muestra el contenido de claves privadas.'),
                lambda:self.worker(lambda:restore_backup(signature[0],Path.home(),password,signature[1],True,signature[2],signature[3],decisions=decisions,expected_review=token,apply_pins=signature[4]),
                                   lambda _:self.clear_passwords()))

        def review_undo(self, *_):
            from backup import undo_restore
            path = self.recovery.get_text()
            def done(result):
                self.undo_review = (path, result['review_token'])
            self.worker(lambda: undo_restore(Path.home(), path), done)

        def apply_undo(self, *_):
            from backup import undo_restore
            path = self.recovery.get_text()
            if not self.undo_review or self.undo_review[0] != path:
                self.status.set_text(tr('Review this recovery record first.', 'Primero revisá este registro de recuperación.'))
                return
            token = self.undo_review[1]
            self.confirm(tr('Recover previous files?', '¿Recuperar archivos anteriores?'),
                tr('This restores previous files and removes newly restored files. Later edits block recovery. GPG imports and applied desktop settings require a separate review.',
                   'Se recuperan archivos anteriores y se quitan los archivos creados por esa restauración. Los cambios posteriores bloquean la recuperación. Las claves GPG importadas y los ajustes de escritorio aplicados requieren una revisión aparte.'),
                lambda: self.worker(lambda: undo_restore(Path.home(), path, True, token)))

        def conda_create(self,*_):
            from backup import create_conda
            recipe,name=self.recipe.get_text(),self.envname.get_text()
            allow_local_paths = self.allow_local_paths.get_active()
            self.confirm(tr('Create a new Conda environment?','¿Crear un entorno Conda nuevo?'),
                         tr('Packages may be downloaded. Review the restored recipe first.','Se podrán descargar paquetes. Revisá primero la receta restaurada.'),
                         lambda:self.worker(lambda:(create_conda(Path.home(),recipe,name,allow_local_paths) or {'created':name})))

        def mock_controls(self):
            main_controls = self.controls
            self.dataset_stack = Gtk.Stack(transition_type=Gtk.StackTransitionType.CROSSFADE)
            sidebar = Gtk.StackSidebar(stack=self.dataset_stack)
            layout = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=18)
            layout.append(sidebar);layout.append(self.dataset_stack)
            self.dataset_stack.set_hexpand(True)
            main_controls.append(layout)
            input_page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
            rules_page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
            export_page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
            self.dataset_stack.add_titled(input_page, 'input', tr('1 · Input', '1 · Origen'))
            self.dataset_stack.add_titled(rules_page, 'rules', tr('2 · Rules and preview', '2 · Reglas y vista previa'))
            self.dataset_stack.add_titled(export_page, 'export', tr('3 · Export', '3 · Exportar'))
            self.controls = input_page
            self.button(tr('Try a fictional example', 'Probar con un ejemplo ficticio'), self.load_example)
            self.file=self.entry(tr('Add CSV, TSV, XLSX or Parquet','Agregar CSV, TSV, XLSX o Parquet'))
            self.button(tr('Choose dataset…','Elegir dataset…'),lambda *_:self.chooser(self.file))
            self.sheet=self.entry(tr('Excel sheet: 0 = first, or exact name','Hoja Excel: 0 = primera, o nombre exacto'),'0')
            self.all_sheets=Gtk.CheckButton(label=tr('Load all Excel sheets','Cargar todas las hojas Excel'),active=True);self.controls.append(self.all_sheets)
            self.separator=self.entry(tr('CSV separator (blank = comma; TSV uses tab)','Separador CSV (vacío = coma; TSV usa tabulador)'))
            self.decimal=self.entry(tr('Decimal separator','Separador decimal'),'.')
            self.strings=self.entry(tr('Read codes as text, comma separated (retains leading zeros)','Leer códigos como texto, separados por comas (conserva ceros iniciales)'))
            self.dates=self.entry(tr('Parse text dates, comma separated','Interpretar fechas textuales, separadas por comas'))
            self.button(tr('Load and add table(s)','Cargar y agregar tabla(s)'),self.load_tables)
            self.controls = rules_page
            self.editor=DatasetEditor();self.controls.append(self.editor.widget)
            self.seed=self.entry(tr('Random seed','Semilla aleatoria'),'20261020')
            self.preset = self.entry(tr('Reusable rules file (.json)', 'Archivo de reglas reutilizables (.json)'))
            self.button(tr('Save rules as…', 'Guardar reglas como…'), self.save_rules)
            self.button(tr('Load rules…', 'Cargar reglas…'), self.load_rules)
            self.button(tr('Validate and preview fictional tables','Validar y previsualizar tablas ficticias'),self.inspect).add_css_class('suggested-action')
            self.controls = export_page
            self.controls.append(Gtk.Label(label=tr('Choose where to save the fictional tables and the Python code that recreates them.', 'Elegí dónde guardar las tablas ficticias y el código Python que las recrea.'), wrap=True, xalign=0))
            self.synthetic_preview = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
            self.controls.append(self.synthetic_preview)
            self.destination=self.entry(tr('New output directory (must not exist)','Directorio nuevo de salida (no debe existir)'))
            self.parent=self.entry(tr('Output parent folder','Carpeta contenedora de salida'))
            self.button(tr('Choose parent folder…','Elegir carpeta contenedora…'),lambda *_:self.chooser(self.parent,folder=True))
            self.controls.append(Gtk.Label(label=tr('Output format (Excel combines tables as sheets)','Formato de salida (Excel combina tablas en hojas)'),xalign=0,wrap=True))
            self.format=Gtk.DropDown.new_from_strings(['CSV','TSV','XLSX','Parquet']);self.controls.append(self.format)
            self.controls.append(Gtk.Label(label=tr('Before sharing, review column names, ranges, retained labels and relationships in the generated code, schema and rule files.', 'Antes de compartir, revisá nombres de columnas, rangos, etiquetas conservadas y relaciones en el código, esquema y archivos de reglas.'), wrap=True, xalign=0))
            self.confirmed=Gtk.CheckButton(label=tr('I reviewed the schema, relationships and validation report. Synthetic does not guarantee anonymity.',
                'Revisé la estructura, las relaciones y el informe de validación. Artificial no garantiza anonimato.'))
            self.controls.append(self.confirmed)
            self.button(tr('Generate tables and standalone Python','Generar tablas y Python autónomo'),self.generate).add_css_class('suggested-action')
            self.controls = main_controls
            from scientific_gtk import attach_scientific
            attach_scientific(self, Gtk, tr)

        def load_example(self, *_):
            from examples import fictional_tables
            def apply():
                def done(tables):
                    self.editor.clear()
                    for name, frame in tables.items():
                        self.editor.add(name, frame)
                    self.editor.tables['people'].columns['person_id'].id.set_active(True)
                    self.editor.tables['visits'].columns['visit_id'].id.set_active(True)
                    self.editor.add_link()
                    self.schema = None
                    self.confirmed.set_active(False)
                    self.dataset_stack.set_visible_child_name('rules')
                    self.status.set_text(tr('Fictional example loaded. Review the linked tables, then validate.', 'Ejemplo ficticio cargado. Revisá las tablas relacionadas y después validá.'))
                self.worker(fictional_tables, done, show=False)
            if self.editor.tables:
                self.confirm(tr('Replace the loaded tables?', '¿Reemplazar las tablas cargadas?'),
                    tr('The current workspace will be replaced with fictional example tables.', 'El área de trabajo actual se reemplazará por las tablas del ejemplo ficticio.'), apply)
            else:
                apply()

        def load_tables(self,*_):
            path=Path(self.file.get_text());sheet=self.sheet.get_text();all_sheets=self.all_sheets.get_active()
            separator=self.separator.get_text() or None;decimal=self.decimal.get_text()
            strings=[v.strip() for v in self.strings.get_text().split(',') if v.strip()]
            dates=[v.strip() for v in self.dates.get_text().split(',') if v.strip()]
            def operation():
                import pandas as pd
                from dataset import read_frame
                if path.suffix.lower()=='.xlsx' and all_sheets:
                    with pd.ExcelFile(path,engine='openpyxl') as book:sheets=list(book.sheet_names)
                    return [(path.stem+'_'+name,read_frame(path,name,separator,decimal,strings,dates)) for name in sheets]
                value=int(sheet) if sheet.isdigit() else sheet
                return [(path.stem,read_frame(path,value,separator,decimal,strings,dates))]
            def done(rows):
                for name,frame in rows:self.editor.add(name,frame)
                self.schema=None;self.confirmed.set_active(False)
                self.dataset_stack.set_visible_child_name('rules')
                self.buffer.set_text(tr('Loaded locally. Edit columns and declare relationships, then validate.','Cargado localmente. Editá columnas y definí relaciones; después validá.'))
            self.worker(operation,done,show=False)

        def save_rules(self, *_):
            if not self.editor.tables:
                self.status.set_text(tr('Load tables and review rules first.', 'Primero cargá tablas y revisá las reglas.'))
                return
            dialog = Gtk.FileChooserNative.new(tr('Save rules', 'Guardar reglas'), self,
                Gtk.FileChooserAction.SAVE, tr('Save', 'Guardar'), tr('Cancel', 'Cancelar'))
            def response(chooser, answer):
                if answer == Gtk.ResponseType.ACCEPT and chooser.get_file():
                    path = chooser.get_file().get_path()
                    tables, edits, relations, links = self.editor.values()
                    seed = self.seed.get_text()
                    from workspace import save_rule_preset
                    self.confirm(tr('Save reusable rules?', '¿Guardar reglas reutilizables?'),
                        tr('The file contains column names, bounds, response labels and relationships. Review it before sharing.',
                           'El archivo contiene nombres de columnas, límites, etiquetas de respuesta y relaciones. Revisalo antes de compartir.'),
                        lambda: self.worker(lambda: save_rule_preset(path, tables, edits, relations, links, seed),
                                            lambda _: self.preset.set_text(path)))
                chooser.destroy()
            dialog.connect('response', response)
            dialog.show()

        def load_rules(self, *_):
            dialog = Gtk.FileChooserNative.new(tr('Load rules', 'Cargar reglas'), self,
                Gtk.FileChooserAction.OPEN, tr('Open', 'Abrir'), tr('Cancel', 'Cancelar'))
            def response(chooser, answer):
                if answer == Gtk.ResponseType.ACCEPT and chooser.get_file():
                    path = chooser.get_file().get_path()
                    tables, _, _, _ = self.editor.values()
                    from workspace import load_rule_preset
                    def done(preset):
                        self.editor.apply_rules(preset)
                        self.seed.set_text(str(preset['seed']))
                        self.preset.set_text(path)
                        self.schema = None
                        self.confirmed.set_active(False)
                        self.dataset_stack.set_visible_child_name('rules')
                    self.worker(lambda: load_rule_preset(path, tables), done, show=False)
                chooser.destroy()
            dialog.connect('response', response)
            dialog.show()

        def mock_signature(self):return self.editor.signature()+'|'+self.seed.get_text()

        def inspect(self,*_):
            try:
                tables,edits,relations,links=self.editor.values();signature=self.mock_signature()
                seed=int(self.seed.get_text())
            except ValueError:self.status.set_text(tr('Use an integer seed.','Usá una semilla entera.'));return
            def operation():
                from workspace import profile_tables,generate_tables,validate_tables
                project=profile_tables(tables,edits,relations,links);fake=generate_tables(project,seed)
                report=validate_tables(project,fake)
                if not report['ok']:raise ValueError('Validation failed: '+str(report['issues']))
                return {'schema':project,'validation':report,'synthetic_preview':{name:frame.head(8).to_json(orient='table',date_format='iso') for name,frame in fake.items()}}
            def done(result):
                self.schema=result['schema'];self.signature=signature;self.confirmed.set_active(False)
                self.show_synthetic_preview(result['synthetic_preview'])
                self.dataset_stack.set_visible_child_name('export')
            self.worker(operation,done)

        def show_synthetic_preview(self, tables):
            while self.synthetic_preview.get_first_child():
                self.synthetic_preview.remove(self.synthetic_preview.get_first_child())
            self.synthetic_preview.append(Gtk.Label(label=tr('Validation passed · preview of fictional rows', 'Validación correcta · vista previa de filas ficticias'), xalign=0, wrap=True, css_classes=['heading']))
            for index, (name, payload) in enumerate(tables.items()):
                table = json.loads(payload)
                columns = list(table['data'][0]) if table['data'] else []
                grid = Gtk.Grid(column_spacing=18, row_spacing=6)
                for column, key in enumerate(columns):
                    heading = Gtk.Label(label=key, xalign=0, max_width_chars=20,
                                        ellipsize=Pango.EllipsizeMode.END, css_classes=['heading'])
                    heading.set_tooltip_text(key)
                    grid.attach(heading, column, 0, 1, 1)
                    for row, record in enumerate(table['data'], start=1):
                        value = '—' if record[key] is None else str(record[key])
                        cell = Gtk.Label(label=value, xalign=0, selectable=True,
                                         max_width_chars=20, ellipsize=Pango.EllipsizeMode.END)
                        cell.set_tooltip_text(value)
                        grid.attach(cell, column, row, 1, 1)
                scroll = Gtk.ScrolledWindow(min_content_height=120, max_content_height=240,
                                           propagate_natural_height=True)
                scroll.set_child(grid)
                expander = Gtk.Expander(label=name, expanded=index == 0)
                expander.set_child(scroll)
                self.synthetic_preview.append(expander)

        def generate(self,*_):
            if not self.schema or self.signature!=self.mock_signature() or not self.confirmed.get_active():
                self.status.set_text(tr('Validate and confirm this configuration first.','Primero validá y confirmá esta configuración.'));return
            from workspace import export_tables
            name=self.destination.get_text();parent=self.parent.get_text()
            if not name:self.status.set_text(tr('Choose a new output directory.','Elegí un directorio nuevo de salida.'));return
            destination=Path(parent)/name if parent else Path(name)
            if parent and (Path(name).name!=name or name in ('.','..')):
                self.status.set_text(tr('Use a simple name within the selected parent folder.','Usá un nombre simple dentro de la carpeta elegida.'));return
            project=self.schema;seed=int(self.seed.get_text());format=['.csv','.tsv','.xlsx','.parquet'][self.format.get_selected()]
            self.worker(lambda:export_tables(project,destination,seed,format))

    class App(Adw.Application):
        def __init__(self):super().__init__(application_id='org.mighty.PersonalEnvironment' if args.tool=='backup' else 'org.mighty.SyntheticData',flags=Gio.ApplicationFlags.NON_UNIQUE if args.preview else Gio.ApplicationFlags.FLAGS_NONE)
        def do_activate(self):
            if not hasattr(self, 'window'):
                self.window = Window(self)
            self.window.present()
            if args.smoke_test:
                def finish():
                    assert not self.window.busy
                    if self.window.backup:
                        assert all(self.window.lookup_action(name) for name in ('help', 'about', 'close'))
                    print(json.dumps({'ui':'PASS','tool':args.tool,'language':'es' if es else 'en','preview':True}))
                    self.quit();return False
                GLib.timeout_add(700,finish)
    return App().run(['mighty-personal'])


if __name__=='__main__':
    try:raise SystemExit(main())
    except (ImportError,ValueError,RuntimeError) as error:raise SystemExit(str(error))
