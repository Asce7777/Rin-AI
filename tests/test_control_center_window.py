"""Exercise real Qt controls without starting Rin, recording audio or networking."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # never a real window, also when this file runs alone

QtCore = pytest.importorskip('PySide6.QtCore')
QtWidgets = pytest.importorskip('PySide6.QtWidgets')
from rin_app.window import ControlCenter


class FakeJobs(QtCore.QObject):
    """Stands in for rin_app.jobs.JobsController: records what the page asks for."""
    changed = QtCore.Signal(dict)
    search_ready = QtCore.Signal(dict)
    notice = QtCore.Signal(str, str)
    stopped = QtCore.Signal()

    def __init__(self):
        super().__init__()
        self.calls = []
        self.state = {}
        self.fit_details = {}
        self.match_list = []
        self.busy = {}                 # what activity() reports
        self.stops_at_once = True      # False: the test decides when the work has stopped

    def snapshot(self): return self.state
    def refresh(self): self.calls.append('refresh')
    def search(self, *args, **kwargs): self.calls.append(('search', args, kwargs)); return 1
    def apply(self, jobs, practice=False): self.calls.append(('apply', jobs, practice)); return True
    def apply_link(self, url, practice=False): self.calls.append(('apply_link', url)); return True
    def sign_in(self, tenant): self.calls.append(('sign_in', tenant)); return True
    def answer(self, row, answers): self.calls.append(('answer', row['job_id'], answers)); return True
    def accept_terms(self, tenant, paragraphs): self.calls.append(('accept_terms', tenant, paragraphs)); return True
    def retry(self, row, practice=None): self.calls.append(('retry', row['job_id'], practice))
    def cancel(self, row): self.calls.append(('cancel', row['job_id']))
    def mark(self, row, state): self.calls.append(('mark', row['job_id'], state))
    def stop(self): self.calls.append('stop')
    def score(self, jobs, again=False): self.calls.append(('score', [job['job_id'] for job in jobs], again))
    def fit(self, job): return self.fit_details.get(job['job_id'])
    def save_criteria(self, **changes): self.calls.append(('save_criteria', changes)); return changes
    def check_now(self): self.calls.append('check_now')
    def activity(self): return dict(self.busy)
    def resume(self): self.calls.append('resume')
    def clear_waiting(self): self.calls.append('clear_waiting')

    def shut_down(self, now):
        self.calls.append(('shut_down', now))
        if self.stops_at_once:
            self.stopped.emit()
    def matches(self): return list(self.match_list)
    def refresh_statuses(self, quiet=False): self.calls.append('refresh_statuses'); return True
    def events(self, row): return [{'at': 1.0, 'kind': 'queued', 'message': 'You asked Rin to apply'}]

    def publish(self, rows, **extra):
        counts = {'active': sum(r['state'] in ('queued', 'working') for r in rows),
                  'needs_you': sum(r['state'].startswith('needs_') or r['state'] in ('failed', 'unconfirmed') for r in rows),
                  'sent': sum(r['state'] in ('submitted', 'already_applied', 'applied_by_you') for r in rows)}
        self.state = {'rows': rows, 'counts': counts, 'worker_running': False, 'signing_in': None,
                      'setup': {'problems': [], 'legal_name': 'Ada B. Lovelace', 'resume': 'resume.pdf',
                                'saved_answers': [], 'accepted_terms': {}},
                      'settings': {'show_browser': True, 'daily_limit': 25}, **extra}
        self.changed.emit(self.state)


def job_row(job_id, state, *, tenant='lockheed', title='Systems Engineer - Early Career', **extra):
    employer = {'lockheed': 'Lockheed Martin', 'northrop': 'Northrop Grumman'}[tenant]
    return {'tenant': tenant, 'employer': employer, 'job_id': job_id, 'title': title, 'location': 'Fort Worth, TX',
            'job_url': f'https://lockheedmartin.eightfold.ai/careers/job/{job_id}', 'state': state, 'stage': '',
            'detail': '', 'questions': [], 'terms': [], 'us': True, 'practice': False, 'requested_at': 1.0,
            'updated_at': 2.0, 'submitted_at': None, 'confirmation': '', 'screenshot': '', **extra}


class FakeChat(QtCore.QObject):
    """Stands in for rin_app.chat.ChatController: records what the Chat page sends."""
    changed = QtCore.Signal(dict)
    message = QtCore.Signal(dict)

    def __init__(self):
        super().__init__()
        self.sent = []
        self.stops = 0
        self.accepts = True
        self.state = {'status': 'off', 'detail': 'Say something to wake Rin.', 'waiting': 0, 'running': False}

    def snapshot(self): return dict(self.state)
    def send(self, text): self.sent.append(text); return self.accepts
    def stop(self): self.stops += 1; return True


class FakeStudio(QtCore.QObject):
    """Stands in for rin_app.studio.StudioController: records what the Studio page asks for."""
    changed = QtCore.Signal(dict)
    notice = QtCore.Signal(str, str)

    def __init__(self):
        super().__init__()
        self.calls = []
        self.state = {}

    def snapshot(self): return self.state
    def refresh(self): self.calls.append('refresh')
    def set_visible(self, visible): self.calls.append(('visible', visible))
    def events(self, episode_id): return []


class FakeBody(QtCore.QObject):
    """Stands in for rin_app.body.BodyController: records what the Dashboard asks of her desktop body."""
    changed = QtCore.Signal(dict)

    def __init__(self):
        super().__init__()
        self.calls = []
        self.state = {'status': 'off', 'detail': 'Rin is not on the desktop.', 'wanted': False, 'running': False, 'owned': False}

    def snapshot(self): return dict(self.state)
    def start(self): self.calls.append('start'); return True
    def stop(self): self.calls.append('stop'); return True
    def ask(self, name): self.calls.append(('ask', name)); return True
    def publish(self, **state): self.state.update(state); self.changed.emit(self.snapshot())


class FakeCamera(QtCore.QObject):
    """Stands in for rin_app.camera.CameraController: records what the Dashboard asks of the room camera."""
    changed = QtCore.Signal(dict)

    def __init__(self):
        super().__init__()
        self.calls = []
        self.state = {'available': False, 'status': 'off', 'detail': 'The camera is off.', 'wanted': False,
                      'owned': False, 'running': False, 'privacy': False, 'people': None}

    def snapshot(self): return dict(self.state)
    def start(self): self.calls.append('start'); return True
    def stop(self): self.calls.append('stop'); return True
    def set_privacy(self, paused): self.calls.append(('set_privacy', paused)); return True
    def publish(self, **state): self.state.update(state); self.changed.emit(self.snapshot())


class FakeController(QtCore.QObject):
    state_changed = QtCore.Signal(dict)
    log_line = QtCore.Signal(str)
    diagnostics_ready = QtCore.Signal(dict)
    error = QtCore.Signal(str)
    shutdown_complete = QtCore.Signal()
    operations_changed = QtCore.Signal(dict)

    def __init__(self):
        super().__init__()
        self.calls = []
        self.jobs = FakeJobs()
        self.chat = FakeChat()
        self.studio = FakeStudio()
        self.body = FakeBody()
        self.camera = FakeCamera()
        self.state = {'status': 'stopped', 'voice_state': 'stopped', 'avatar_state': 'closed',
                      'settings': {'input_device': None, 'output_device': None,
                                   'stt_profile': 'turbo', 'show_avatar': True,
                                   'allow_cloud_transcription': False},
                      'input_devices': [{'id': None, 'label': 'System default microphone'},
                                        {'id': 'usb-mic', 'label': 'USB microphone'}],
                      'output_devices': [{'id': None, 'label': 'System default speakers'}],
                      'effective_stt': None, 'pending_restart': False}

    def snapshot(self):
        return self.state

    def start(self): self.calls.append('start')
    def stop(self): self.calls.append('stop')
    def restart(self): self.calls.append('restart')
    def refresh_devices(self): self.calls.append('refresh_devices')
    def open_workshop(self): self.calls.append('open_workshop')
    def open_model(self): self.calls.append('open_model')
    def shutdown(self): self.calls.append('shutdown')
    def start_tasks(self): self.calls.append('start_tasks')
    def stop_tasks(self): self.calls.append('stop_tasks')
    def start_all(self): self.calls.append('start_all')
    def stop_all(self): self.calls.append('stop_all')
    def refresh_operations(self): self.calls.append('refresh_operations')
    def set_dashboard_visible(self, visible): pass

    def calibrate(self):
        self.calls.append('calibrate')
        self.state['calibrating'] = True
        self.state_changed.emit(self.state)

    def cancel_calibration(self):
        self.calls.append('cancel_calibration')
        self.state['calibrating'] = False
        self.state_changed.emit(self.state)

    def run_diagnostics(self):
        self.calls.append('run_diagnostics')
        self.diagnostics_ready.emit({'ok': True, 'microphone_opened': False})

    def save_settings(self, settings):
        self.calls.append(('save_settings', settings))
        self.state['settings'] = {**self.state['settings'], **settings}     # the real controller merges too
        self.state_changed.emit(self.state)
        return True


@pytest.fixture(scope='module')
def app():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app.setQuitOnLastWindowClosed(False)
    return app


@pytest.fixture
def window(app):
    controller = FakeController()
    window = ControlCenter(controller)
    yield window, controller
    window._allow_close = True
    window.close()
    window.deleteLater()
    app.processEvents()


def test_window_does_not_start_session_or_enable_cloud_by_opening(window):
    ui, controller = window
    assert controller.calls == []
    assert ui.start_button.isEnabled()
    assert not ui.stop_button.isEnabled()
    assert not ui.cloud_checkbox.isChecked()
    assert not ui.save_button.isEnabled()
    assert not ui.artwork.pixmap.isNull()


def test_start_stop_and_workshop_buttons_dispatch_real_backend_commands(window):
    ui, controller = window
    ui.start_button.click()
    ui.workshop_button.click()
    assert controller.calls == ['start', 'open_workshop']
    controller.state.update(status='running', voice_state='listening', avatar_state='visible')
    controller.state_changed.emit(controller.state)
    assert not ui.start_button.isEnabled()
    assert ui.stop_button.isEnabled()
    assert ui.voice_status.text() == 'Listening'
    ui.stop_button.click()
    assert controller.calls[-1] == 'stop'


def test_unsaved_audio_edits_survive_unrelated_status_updates_and_save_exact_values(window):
    ui, controller = window
    ui.input_combo.setCurrentIndex(ui.input_combo.findData('usb-mic'))
    ui.profile_combo.setCurrentIndex(ui.profile_combo.findData('small'))
    ui.cloud_checkbox.setChecked(True)
    controller.state.update(status='starting', detail='Loading models')
    controller.state_changed.emit(controller.state)
    assert ui.input_combo.currentData() == 'usb-mic'
    assert ui.profile_combo.currentData() == 'small'
    assert ui.save_button.isEnabled()
    ui.save_button.click()
    method, saved = controller.calls[-1]
    assert method == 'save_settings'
    assert saved == {'input_device': 'usb-mic', 'output_device': '', 'stt_profile': 'small',
                     'show_avatar': True, 'allow_cloud_transcription': True, 'chattiness': 'normal'}
    assert not ui.save_button.isEnabled()


def test_close_waits_for_owned_session_shutdown(window, app):
    ui, controller = window
    ui.close()
    assert controller.calls == ['shutdown']
    assert ui._closing and not ui._allow_close
    ui.close()
    assert controller.calls == ['shutdown']
    controller.shutdown_complete.emit()
    app.processEvents()
    assert ui._allow_close


def test_diagnostics_and_log_are_available_without_starting_session(window):
    ui, controller = window
    ui.run_diagnostics()
    assert controller.calls == ['run_diagnostics']
    assert 'microphone_opened' in ui.diagnostics_text.toPlainText()
    assert ui.diagnostics_button.isEnabled()
    controller.log_line.emit('Session stopped.')
    assert ui.log_view.toPlainText() == 'Session stopped.'
    assert ui.latest_activity.text() == 'Session stopped.'
    ui.clear_log()
    assert ui.log_view.toPlainText() == ''


def test_unavailable_selected_device_remains_visible_and_is_not_silently_replaced(window):
    ui, controller = window
    controller.state['settings']['input_device'] = 'unplugged-mic'
    controller.state_changed.emit(controller.state)
    assert ui.input_combo.currentData() == 'unplugged-mic'
    assert 'unavailable' in ui.input_combo.currentText()


def test_numeric_device_zero_is_not_confused_with_system_default(window):
    ui, controller = window
    controller.state['input_devices'] = [{'id': 0, 'label': 'Device zero'}]
    controller.state_changed.emit(controller.state)
    ui.input_combo.setCurrentIndex(ui.input_combo.findData('0'))
    ui.save_preferences()
    assert controller.state['settings']['input_device'] == '0'


def test_microphone_measurement_starts_only_on_click_and_can_be_cancelled(window):
    ui, controller = window
    assert 'calibrate' not in controller.calls
    assert ui.measure_button.isEnabled()
    ui.measure_button.click()
    assert controller.calls == ['calibrate']
    assert ui.pages.currentIndex() == ui.ACTIVITY
    assert not ui.start_button.isEnabled()
    assert not ui.measure_button.isEnabled()
    assert ui.voice_status.text() == 'Measuring locally'
    assert ui.status_pill.text() == 'Microphone check'
    assert not ui.cancel_calibration_button.isHidden()
    controller.log_line.emit('[Microphone] QUIET (4s): Remain quiet.')
    assert ui.calibration_status.text() == 'QUIET (4s): Remain quiet.'
    ui.cancel_calibration_button.click()
    assert controller.calls[-1] == 'cancel_calibration'
    assert ui.start_button.isEnabled()
    assert 'cancelled' in ui.calibration_status.text()


def test_measurement_does_not_contend_with_running_rin_or_use_unsaved_microphone(window):
    ui, controller = window
    ui.input_combo.setCurrentIndex(ui.input_combo.findData('usb-mic'))
    assert not ui.measure_button.isEnabled()
    ui.measure_microphone()
    assert not controller.calls
    ui.save_preferences()
    assert ui.measure_button.isEnabled()
    controller.state['status'] = 'running'
    controller.state_changed.emit(controller.state)
    assert not ui.measure_button.isEnabled()
    ui.measure_microphone()
    assert 'calibrate' not in controller.calls


def test_measurement_results_are_shown_in_activity(window):
    ui, controller = window
    controller.diagnostics_ready.emit({'calibration': {'advice': ['Move the microphone closer.']}, 'recorded_audio': False})
    assert 'Move the microphone closer.' in ui.diagnostics_text.toPlainText()
    assert 'complete' in ui.calibration_status.text()


def test_configured_model_is_not_presented_as_observed_until_runtime_reports_it(window):
    ui, controller = window
    controller.state.update(status='running', effective_stt={'model': 'large-v3-turbo'})
    controller.state_changed.emit(controller.state)
    assert ui.model_status_heading.text() == 'CONFIGURED MODEL'
    assert ui.effective_summary.text() == 'Configured: large-v3-turbo'
    actual = {'label': 'large-v3-turbo · CPU int8'}
    controller.state.update(observed_stt=actual, effective_stt=actual)
    controller.state_changed.emit(controller.state)
    assert ui.model_status_heading.text() == 'ACTIVE TRANSCRIPTION'
    assert ui.effective_summary.text() == 'Active: large-v3-turbo · CPU int8'


def test_external_discord_is_visible_without_claiming_stop_control(window):
    ui, controller = window
    controller.state.update(task_status='external', task_owned=False,
                            task_detail='Running in another window.', discord_connection='unverified')
    controller.state_changed.emit(controller.state)
    assert ui.task_pill.text() == 'Running elsewhere'
    assert ui.discord_status.text() == 'Not verified'
    assert ui.status_pill.text() == 'Services active'
    assert not ui.stop_tasks_button.isEnabled()
    assert not ui.start_tasks_button.isEnabled()
    ui.stop_tasks_button.click()
    assert controller.calls == []


def test_voice_is_the_default_service_and_discord_is_explicit(window):
    ui, controller = window
    controller.state.update(task_status='stopped', task_owned=False)
    controller.state_changed.emit(controller.state)
    assert ui.mode_combo.currentData() == 'voice'
    ui.mode_combo.setCurrentIndex(ui.mode_combo.findData('tasks'))
    ui.launch_button.click()
    ui.start_tasks_button.click()
    assert controller.calls == ['start_tasks', 'start_tasks']
    ui.mode_combo.setCurrentIndex(ui.mode_combo.findData('both'))
    ui.launch_button.click()
    assert controller.calls[-1] == 'start_all'
    controller.state.update(task_status='running', task_owned=True, discord_connection='connected')
    controller.state_changed.emit(controller.state)
    ui.stop_tasks_button.click()
    assert controller.calls[-1] == 'stop_tasks'


def test_owned_discord_can_be_stopped_when_health_refresh_is_unavailable(window):
    ui, controller = window
    controller.state.update(task_status='unknown', task_owned=True, task_pid=123,
                            task_detail='Health refresh unavailable.', discord_connection='unverified')
    controller.state_changed.emit(controller.state)
    assert not ui.start_tasks_button.isEnabled()
    assert ui.stop_tasks_button.isEnabled()
    ui.stop_tasks_button.click()
    assert controller.calls == ['stop_tasks']


def test_audio_inventory_is_requested_only_when_audio_page_is_opened(window):
    ui, controller = window
    assert not controller.calls
    ui.set_page(ui.AUDIO)
    assert controller.calls == ['refresh_devices']


def test_there_is_one_jobs_page_and_no_separate_tasks_or_applications_pages(window):
    ui, _controller = window
    assert [title for title, _ in ui.PAGE_TITLES] == ['Dashboard', 'Chat', 'Jobs', 'Studio', 'Voice & audio', 'Activity']
    assert ui.pages.count() == 6
    assert not hasattr(ui, 'tasks_page') and not hasattr(ui, 'applications_page')
    # The launcher's --page names must point at the same pages, in the same order.
    from rin_app.__main__ import PAGES
    assert PAGES == ('overview', 'chat', 'jobs', 'studio', 'audio', 'activity')
    assert [ui.DASHBOARD, ui.CHAT, ui.JOBS, ui.STUDIO, ui.AUDIO, ui.ACTIVITY] == list(range(6))


def test_chat_page_sends_typed_text_and_shows_the_conversation(window):
    ui, controller = window
    page, chat = ui.chat_page, controller.chat
    ui.set_page(ui.CHAT)
    assert page.transcript == [] and chat.sent == []      # opening the page starts nothing

    page.input.setPlainText('  How is the GPU?  ')
    page.send_button.click()
    assert chat.sent == ['How is the GPU?']
    assert page.input.toPlainText() == ''
    assert page.transcript == [{'role': 'you', 'text': 'How is the GPU?'}]

    chat.message.emit({'role': 'rin', 'text': 'Cool and **bored**: 41 degrees.'})
    chat.message.emit({'role': 'notice', 'text': 'Hey, reminder: stretch'})
    assert [item['role'] for item in page.transcript] == ['you', 'rin', 'notice']
    shown = page.view.toPlainText()
    assert 'How is the GPU?' in shown and 'Cool and bored: 41 degrees.' in shown and 'reminder: stretch' in shown
    assert '**' not in shown                                # Rin's markdown is rendered, not shown raw

    # Whitespace is not a message, and a refused send keeps what was typed.
    page.input.setPlainText('   ')
    page.send_button.click()
    assert chat.sent == ['How is the GPU?']
    chat.accepts = False
    page.input.setPlainText('still here?')
    page.send_button.click()
    assert page.input.toPlainText() == 'still here?' and len(page.transcript) == 3


def test_chat_page_status_follows_the_worker_and_text_typed_by_the_user_is_never_interpreted(window):
    ui, controller = window
    page, chat = ui.chat_page, controller.chat
    page.clear()
    chat.changed.emit({'status': 'thinking', 'detail': 'Rin is thinking…', 'waiting': 3, 'running': True})
    assert page.status.text() == 'Thinking' and '3 messages waiting' in page.detail.text()
    assert page.end_button.isEnabled()
    page.end_button.click()
    assert chat.stops == 1
    chat.changed.emit({'status': 'off', 'detail': 'Chat is off.', 'waiting': 0, 'running': False})
    assert page.status.text() == 'Asleep' and not page.end_button.isEnabled()

    chat.accepts = True
    assert page.send('<b>bold</b> and # heading')
    assert '<b>bold</b> and # heading' in page.view.toPlainText()


def test_dashboard_shows_this_computers_vitals_and_dashes_when_unknown(window):
    ui, controller = window
    controller.operations_changed.emit({'warnings': [], 'vitals': {
        'cpu_percent': 12.4, 'ram_percent': 54.0, 'ram_used_gb': 17.2, 'ram_total_gb': 31.1,
        'gpus': [{'name': 'RTX 5090', 'load_percent': 38.0, 'temperature_c': 91.0,
                  'vram_used_gb': 18.4, 'vram_total_gb': 31.8}],
        'disks': [{'drive': 'C:', 'free_gb': 426.0, 'total_gb': 930.0, 'free_percent': 45.8}]}})
    assert ui.vital_values['cpu'].text() == '12%'
    assert ui.vital_values['ram'].text() == '17 / 31 GB'
    assert ui.vital_values['gpu'].text() == '38% · 91°C'
    assert ui.vital_values['gpu'].property('tone') == 'error'      # a hot card is called out
    assert ui.vital_values['vram'].text() == '18 / 32 GB'
    assert ui.vital_values['disk'].text() == '426 GB free'
    # The ring gauges follow the same readings, and take the same warning colour.
    assert ui.vital_gauges['cpu'].value() == pytest.approx(0.124)
    assert ui.vital_gauges['ram'].value() == pytest.approx(0.54)
    assert ui.vital_gauges['gpu'].value() == pytest.approx(0.38) and ui.vital_gauges['gpu'].tone() == 'error'
    assert ui.vital_gauges['vram'].value() == pytest.approx(18.4 / 31.8)
    controller.operations_changed.emit({'warnings': []})
    assert {value.text() for value in ui.vital_values.values()} == {'—'}
    assert {gauge.value() for gauge in ui.vital_gauges.values()} == {None}


def test_model_panel_is_a_still_until_the_live_model_is_asked_for_and_closes_with_the_app(window):
    ui, controller = window
    stage = ui.stage
    assert not stage.live and ui.artwork is stage.artwork and not ui.artwork.pixmap.isNull()
    loaded = []
    stage._factory = lambda parent: loaded.append(QtWidgets.QLabel('live model', parent)) or loaded[-1]
    stage.load_button.click()
    assert stage.live and len(loaded) == 1 and controller.calls == []     # loading her model starts no service
    ui._shutdown_finished()
    assert not stage.live


def test_chattiness_is_a_saved_preference(window):
    ui, controller = window
    ui.set_page(ui.AUDIO)
    assert ui.chattiness_combo.currentData() == 'normal'
    ui.chattiness_combo.setCurrentIndex(ui.chattiness_combo.findData('chatty'))
    assert ui.save_button.isEnabled()
    ui.save_button.click()
    method, saved = controller.calls[-1]
    assert method == 'save_settings' and saved['chattiness'] == 'chatty'


# ---- Jobs page ------------------------------------------------------------------------

def search_results():
    def job(job_id, title, level, state=''):
        return {'tenant': 'lockheed', 'employer': 'Lockheed Martin', 'job_id': job_id, 'title': title,
                'location': 'Fort Worth, TX', 'level': level, 'posted_ts': 1.0, 'us': True, 'state': state,
                'job_url': f'https://lockheedmartin.eightfold.ai/careers/job/{job_id}'}
    return {'request_id': 1, 'tenant': 'lockheed', 'start': 0, 'total': 40, 'next_start': 30,
            'jobs': [job('101', 'Systems Engineer - Early Career', 'entry'), job('102', 'Systems Engineer Sr', 'senior'),
                     job('103', 'Software Engineer', 'open', 'submitted'), job('104', 'Test Engineer', 'open')]}


def test_search_then_apply_queues_exactly_the_ticked_roles(window):
    ui, controller = window
    jobs, page = controller.jobs, ui.jobs_page
    page.query.setText('systems engineer')
    page.location.setText('Texas')
    page.search()
    assert jobs.calls == [('search', ('lockheed', 'systems engineer', 'Texas'), {})]
    assert not page.apply_button.isEnabled()
    jobs.search_ready.emit(search_results())
    # Senior titles and roles already applied to are hidden by default...
    assert [page.results.item(row, 1).text() for row in range(page.results.rowCount())] == [
        'Systems Engineer - Early Career', 'Test Engineer']
    assert jobs.calls[-1] == ('score', ['101', '104'], False)       # ...and what is left gets a fit score
    # ...and when shown, a role already sent cannot be ticked again.
    page.hide_applied.setChecked(False)
    assert page.results.item(1, 5).text() == 'Sent'
    assert not page.results.item(1, 0).flags() & QtCore.Qt.ItemFlag.ItemIsUserCheckable
    page.results.item(0, 0).setCheckState(QtCore.Qt.CheckState.Checked)
    page.results.item(2, 0).setCheckState(QtCore.Qt.CheckState.Checked)
    assert page.apply_button.text() == 'Apply to selected (2)'
    page.apply_button.click()
    name, queued, practice = jobs.calls[-1]
    assert name == 'apply' and practice is False
    assert [item['job_id'] for item in queued] == ['101', '104']
    assert page._tab == 'progress'            # the user lands where the work shows up


def test_senior_titles_can_be_shown_and_practice_run_is_separate(window):
    ui, controller = window
    page = ui.jobs_page
    controller.jobs.search_ready.emit(search_results())
    page.early_only.setChecked(False)
    assert page.results.rowCount() == 3
    page.hide_applied.setChecked(False)
    assert page.results.rowCount() == 4
    page.results.item(1, 0).setCheckState(QtCore.Qt.CheckState.Checked)
    page.practice_button.click()
    assert controller.jobs.calls[-1] == ('apply', [{'tenant': 'lockheed', 'job_id': '102', 'title': 'Systems Engineer Sr',
                                                    'location': 'Fort Worth, TX', 'us': True}], True)


def test_signed_out_employer_gets_one_plain_sentence_and_one_button(window):
    ui, controller = window
    page = ui.jobs_page
    controller.jobs.publish([job_row('201', 'needs_sign_in', tenant='northrop', detail='Sign in to Northrop Grumman.'),
                             job_row('202', 'needs_sign_in', tenant='northrop')])
    assert 'signed out of Northrop Grumman' in page.banner_text.text()
    assert '2 applications are waiting' in page.banner_text.text()
    assert page.banner_action.text() == 'Sign in to Northrop Grumman'
    assert page.tab_buttons['needs'].text() == 'Needs you · 2'
    page.banner_action.click()
    assert controller.jobs.calls[-1] == ('sign_in', 'northrop')
    assert ui.metric_values['needs_you'].text() == '2'
    assert ui.dashboard_heading.text() == 'Rin needs you for a moment.'


def test_live_stage_is_shown_while_rin_is_applying(window):
    ui, controller = window
    page = ui.jobs_page
    row = job_row('301', 'working', stage='Answering questions')
    controller.jobs.publish([row, job_row('302', 'queued')])
    assert 'Rin is applying: Systems Engineer - Early Career — Answering questions' in page.banner_text.text()
    assert '1 more waiting' in page.banner_text.text()
    assert ui.dashboard_heading.text() == 'Rin is applying for you.'
    page.set_tab('progress')
    assert page.queue.item(0, 2).text() == 'Answering questions'
    controller.jobs.publish([dict(row, stage='Submitting'), job_row('302', 'queued')])
    assert page.queue.item(0, 2).text() == 'Submitting' and page.stage_label.text() == 'Submitting'
    page.banner_secondary.click()
    assert controller.jobs.calls[-1] == 'stop'


def test_questions_are_answered_in_place_and_typing_survives_refreshes(window):
    ui, controller = window
    page = ui.jobs_page
    questions = [{'key': 'a', 'label': 'Are you willing to work a rotating shift?', 'kind': 'choice',
                  'options': ['Yes', 'No'], 'required': True, 'reason': ''},
                 {'key': 'b', 'label': 'Desired start date', 'kind': 'text', 'options': [], 'required': True, 'reason': ''}]
    row = job_row('401', 'needs_answers', detail='2 questions need your answer.', questions=questions)
    controller.jobs.publish([row])
    page.banner_action.click()                       # "Answer now" jumps straight to the job
    assert page._tab == 'needs' and len(page._editors) == 2
    choice, text = page._editors[0][1], page._editors[1][1]
    text.setText('January 2027')
    controller.jobs.publish([dict(row, updated_at=99.0)])      # periodic refresh while the user types
    assert page._editors[1][1] is text and text.text() == 'January 2027'
    page._save_answers(row)
    assert not any(call[0] == 'answer' for call in controller.jobs.calls if isinstance(call, tuple))   # one answer still missing
    choice.setCurrentIndex(choice.findData('No'))
    page._save_answers(row)
    assert controller.jobs.calls[-1] == ('answer', '401', {'Are you willing to work a rotating shift?': 'No',
                                                             'Desired start date': 'January 2027'})


def test_each_blocker_offers_its_own_fix(window):
    ui, controller = window
    page = ui.jobs_page

    def actions_for(row):
        controller.jobs.publish([row])
        page.show_row(row)
        return [widget.text() for widget in page.findChildren(QtWidgets.QPushButton)
                if widget.isVisibleTo(page) and widget.parent() is not None and widget.parent().objectName() == 'DetailBody']

    assert 'Try again' in actions_for(job_row('501', 'failed', detail='The page did not load.'))
    unconfirmed = actions_for(job_row('502', 'unconfirmed', detail='Submit was sent but no confirmation appeared.'))
    assert 'It was sent' in unconfirmed and 'Not sent — try again' in unconfirmed
    assert 'Apply for real' in actions_for(job_row('503', 'ready', detail='Practice run finished.'))
    assert 'Read and accept' in actions_for(job_row('504', 'needs_terms', terms=['I certify the information is accurate.']))
    sent = actions_for(job_row('505', 'submitted', detail='Lockheed Martin confirmed the application.'))
    assert 'Try again' not in sent and 'Remove from list' not in sent


def test_pasted_link_is_applied_and_cleared(window):
    ui, controller = window
    page = ui.jobs_page
    page.link.setText('https://jobs.northropgrumman.com/careers/job/1340075191166')
    page._apply_link()
    assert controller.jobs.calls[-1] == ('apply_link', 'https://jobs.northropgrumman.com/careers/job/1340075191166')
    assert page.link.text() == ''


def test_find_list_filters_by_recency_sorts_by_fit_and_explains_a_match(window):
    import time
    ui, controller = window
    jobs, page = controller.jobs, ui.jobs_page
    report = search_results()
    now = time.time()
    for job, days in zip(report['jobs'], (1, 2, 3, 20)):
        job['posted_ts'] = now - days * 86400
    report['jobs'][3]['us'] = False
    jobs.search_ready.emit(report)
    assert [page.results.item(row, 1).text() for row in range(page.results.rowCount())] == ['Systems Engineer - Early Career']
    page.us_only.setChecked(False)
    page.hide_applied.setChecked(False)
    assert page.results.rowCount() == 3 and page.results.item(2, 5).text() == 'Outside U.S.'
    page.posted.setCurrentIndex(page.posted.findData(7))            # only the last week
    assert page.results.rowCount() == 2
    page.posted.setCurrentIndex(0)
    # Scores arrive with a refresh: the list shows them and can be sorted by them.
    jobs.fit_details = {'104': {'eligible': True, 'summary': 'Match: meets the degree and experience asked.',
                                'qualification_score': 100, 'interest': 85, 'interest_why': 'Core duties are test work.',
                                'evaluated_at': 1.0, 'qualifications': [
                                    {'text': "Bachelor's degree in engineering", 'met': True, 'why': "Your Master's degree meets this"},
                                    {'text': 'Active Secret clearance', 'met': False, 'why': 'You have none'}]}}
    jobs.publish([], fits={'lockheed/104': [True, 100, 85], 'lockheed/101': [False, 50, 40]}, scoring=[0, 0])
    assert page.results.item(0, 4).text() == '50% · 40%' and page.results.item(2, 4).text() == '✓ 100% · 85%'
    page.sort.setCurrentIndex(page.sort.findData('fit'))
    assert page.results.item(0, 1).text() == 'Test Engineer'
    assert '1 match' in page.result_summary.text()
    page.results.selectRow(0)
    shown = [label.text() for label in page.findChildren(QtWidgets.QLabel)]
    assert any(text.startswith('✓') and "Bachelor's degree" in text for text in shown)
    assert any(text.startswith('✗') and 'Active Secret clearance' in text for text in shown)
    assert any('85% match for what you want' in text for text in shown)
    page.match_button.click()
    assert [job['job_id'] for job in page._checked()] == ['104']


def test_auto_apply_is_off_until_confirmed_and_needs_setup_first(window):
    ui, controller = window
    jobs, page = controller.jobs, ui.jobs_page
    criteria = {'auto_apply': False, 'check_hours': 3, 'min_qualifications': 70, 'min_interest': 70}
    jobs.publish([], criteria=criteria, criteria_problems=[], scout={'running': False})
    assert not page.auto_toggle.isChecked() and page.auto_text.text().startswith('Off.')
    page._confirm_auto = lambda snapshot: False                    # the user says no
    page.auto_toggle.click()
    assert not page.auto_toggle.isChecked() and not any(call[0] == 'save_criteria' for call in jobs.calls if isinstance(call, tuple))
    page._confirm_auto = lambda snapshot: True
    page.auto_toggle.click()
    assert ('save_criteria', {'auto_apply': True}) in jobs.calls and jobs.calls[-1] == 'check_now'
    jobs.publish([], criteria={**criteria, 'auto_apply': True}, criteria_problems=[],
                 scout={'running': False, 'at': 1.0, 'message': 'Checked 4 new postings: 1 match queued for Rin to apply.'})
    assert page.auto_toggle.isChecked() and '1 match queued' in page.auto_text.text()
    # What the checks found can be listed without searching, from every employer at once.
    jobs.match_list = [dict(job, tenant='northrop', employer='Northrop Grumman') for job in search_results()['jobs'][:1]]
    page.matches_button.click()
    assert page.results.rowCount() == 1 and page.results.item(0, 1).text() == 'Systems Engineer - Early Career'


def test_sent_shows_the_employers_status_and_flags_what_needs_you(window):
    ui, controller = window
    jobs, page = controller.jobs, ui.jobs_page
    rows = [job_row('201', 'already_applied', title='Role A', status='Thank you for applying.', status_kind='received', submitted_at=40.0),
            job_row('202', 'already_applied', title='Role B', status='Rejected', status_kind='rejected', submitted_at=30.0),
            job_row('203', 'submitted', title='Role C', status='Your Next Step: Additional information needed.',
                    status_kind='action', submitted_at=20.0),
            job_row('204', 'already_applied', title='Role D', status='We are currently reviewing all applications.',
                    status_kind='review', submitted_at=10.0)]
    jobs.publish(rows, synced_at=1.0)
    assert 'need' in page.banner_text.text() and 'Additional information needed' in page.banner_text.text()
    page.banner_action.click()                                      # "Show me" opens Sent filtered to what needs you
    assert page._tab == 'sent' and page.queue.rowCount() == 1 and page.queue.item(0, 2).text() == 'Action needed'
    assert any('Additional information needed' in label.text() for label in page.findChildren(QtWidgets.QLabel))
    page.sent_filter.setCurrentIndex(0)
    assert [page.queue.item(row, 2).text() for row in range(4)] == ['Received', 'Rejected', 'Action needed', 'Under review']
    page.sent_filter.setCurrentIndex(page.sent_filter.findData('ended'))
    assert page.queue.rowCount() == 1 and page.queue.item(0, 0).text() == 'Role B'
    page.sync_button.click()
    assert jobs.calls[-1] == 'refresh_statuses'


def test_shut_down_with_nothing_running_stops_everything_and_closes(window):
    ui, controller = window
    ui.shutdown_button.click()
    assert controller.jobs.calls[-1] == ('shut_down', True)       # application work first...
    assert controller.calls[-1] == 'shutdown'                     # ...then voice, Discord and the window
    assert not ui.centralWidget().isEnabled()


def test_shut_down_mid_application_asks_and_can_be_cancelled(window):
    ui, controller = window
    controller.jobs.busy = {'applying': True, 'checking': False, 'waiting': 3, 'title': 'Systems Engineer - E2', 'stage': 'Answering questions'}
    asked = []
    ui._ask_shutdown = lambda busy: asked.append(busy) or None     # the user presses Cancel
    ui.shutdown_button.click()
    assert asked and asked[0]['waiting'] == 3
    assert not any(isinstance(call, tuple) and call[0] == 'shut_down' for call in controller.jobs.calls)
    assert 'shutdown' not in controller.calls and ui.centralWidget().isEnabled()


def test_finishing_the_current_application_waits_before_closing_and_can_be_cut_short(window, app):
    ui, controller = window
    controller.jobs.busy = {'applying': True, 'checking': False, 'waiting': 0, 'title': 'Systems Engineer - E2', 'stage': 'Signing'}
    controller.jobs.stops_at_once = False
    ui._ask_shutdown = lambda busy: 'finish'
    ui.close()                                                     # the close box behaves like the button
    assert controller.jobs.calls[-1] == ('shut_down', False)
    assert 'shutdown' not in controller.calls                      # still waiting for the application to finish
    assert 'Finishing this application' in ui.footer_status.text() and ui._waiting_box is not None
    ui._waiting_box.buttons()[0].click()                           # "Stop now"
    assert controller.jobs.calls[-1] == ('shut_down', True)
    controller.jobs.stopped.emit()
    assert controller.calls[-1] == 'shutdown' and ui._waiting_box is None


def test_applications_left_waiting_are_offered_to_continue_not_started_silently(window):
    ui, controller = window
    jobs, page = controller.jobs, ui.jobs_page
    jobs.publish([job_row('301', 'queued'), job_row('302', 'queued')], worker_running=False, starting=False)
    assert 'waiting from before' in page.banner_text.text() and page.banner_action.text() == 'Continue'
    page.banner_action.click()
    assert jobs.calls[-1] == 'resume'
    page.banner_secondary.click()
    assert jobs.calls[-1] == 'clear_waiting'
    jobs.publish([job_row('301', 'queued')], worker_running=False, starting=True)      # just asked: she is starting
    assert 'Rin is starting' in page.banner_text.text()


def test_the_dashboard_brings_rin_onto_the_desktop_and_passes_on_what_you_ask_of_her(app):
    controller = FakeController()
    window = ControlCenter(controller)
    stage = window.stage
    assert stage.desktop_button.text() == 'Bring Rin onto the desktop' and controller.body.calls == []
    assert not any(ask.isEnabled() for ask in window.ask_buttons.values())      # nobody to ask yet
    stage.desktop_button.click()
    assert controller.body.calls == ['start']
    assert not window.stop_all_button.isEnabled()
    controller.body.publish(status='starting', wanted=True, owned=True, detail='Loading her model…')
    # A renderer that never reports ready must not trap her there: both ways out stay available.
    assert stage.desktop_button.text() == 'Coming out…' and stage.desktop_button.isEnabled()
    assert window.stop_all_button.isEnabled()
    stage.desktop_button.click()
    assert controller.body.calls == ['start', 'stop']
    window.stop_all_button.click()
    assert controller.calls[-1] == 'stop_all'
    controller.body.publish(status='stopping', wanted=False, detail='Rin is leaving the desktop…')
    assert stage.desktop_button.text() == 'Heading home…' and not stage.desktop_button.isEnabled()
    controller.body.publish(status='error', wanted=True, owned=True, detail='Rin has not appeared on the desktop for a minute.')
    assert stage.desktop_button.text() == 'Send Rin home' and stage.desktop_button.isEnabled()
    assert window.body_pill.text() == 'Needs attention' and window.stop_all_button.isEnabled()
    assert 'not appeared' in stage.desktop_state.text()
    controller.body.publish(status='on', running=True, detail='Climbing onto a window · feeling curious')
    assert stage.desktop_button.text() == 'Send Rin home' and stage.desktop_button.isEnabled()
    assert window.body_pill.text() == 'On desktop' and window.body_pill.property('tone') == 'mint'
    assert 'Climbing onto a window' in window.body_detail.text() and 'Climbing onto a window' in stage.desktop_state.text()
    assert all(ask.isEnabled() for ask in window.ask_buttons.values())
    window.ask_buttons['play'].click()
    window.ask_buttons['nap'].click()
    assert controller.body.calls[-2:] == [('ask', 'play'), ('ask', 'nap')]
    stage.desktop_button.click()
    assert controller.body.calls[-1] == 'stop'
    controller.body.publish(status='off', wanted=False, running=False, owned=False, detail='Rin is not on the desktop.')
    assert stage.desktop_button.text() == 'Bring Rin onto the desktop' and window.body_pill.text() == 'At home'
    assert not window.stop_all_button.isEnabled()
    assert not any(ask.isEnabled() for ask in window.ask_buttons.values())
    window._allow_close = True
    window.close()


def test_the_room_camera_strip_is_there_only_with_a_camera_and_switches_and_pauses_it(app):
    controller = FakeController()
    window = ControlCenter(controller)
    camera = controller.camera
    assert window.camera_panel.isHidden()                                       # no camera set up: nothing to show
    camera.publish(available=True)
    assert not window.camera_panel.isHidden()
    assert window.camera_pill.text() == 'Off' and window.camera_button.text() == 'Turn on'
    assert not window.camera_pause_button.isEnabled() and not window.stop_all_button.isEnabled()
    assert window.camera_launch_checkbox.isChecked()                            # on with the app unless you say otherwise
    window.camera_button.click()
    assert camera.calls == ['start']
    camera.publish(status='starting', wanted=True, owned=True, detail='Starting the camera…')
    assert window.camera_pill.text() == 'Starting' and window.camera_button.text() == 'Turn off'
    assert window.stop_all_button.isEnabled()                                   # "Stop all" covers it from here on
    camera.publish(status='on', running=True, detail='One person is in view, 0.8 m away.')
    assert window.camera_pill.text() == 'On' and window.camera_pill.property('tone') == 'mint'
    assert window.camera_detail.text() == 'One person is in view, 0.8 m away.'
    window.camera_pause_button.click()
    assert camera.calls[-1] == ('set_privacy', True)
    camera.publish(status='private', privacy=True, detail='Paused. Rin gets nothing from the camera until you resume it.')
    assert window.camera_pill.text() == 'Paused' and window.camera_pause_button.text() == 'Resume'
    window.camera_pause_button.click()
    assert camera.calls[-1] == ('set_privacy', False)
    camera.publish(status='on', privacy=False)
    window.camera_button.click()
    assert camera.calls[-1] == 'stop'
    camera.publish(status='stopping', wanted=False, detail='Turning the camera off…')
    assert window.camera_pill.text() == 'Turning off' and not window.camera_button.isEnabled()
    camera.publish(status='off', owned=False, running=False, detail='The camera is off.')
    assert window.camera_button.text() == 'Turn on' and window.camera_button.isEnabled()
    assert not window.stop_all_button.isEnabled()
    # A camera program started outside the app: used, shown, and not something "Stop all" claims to stop.
    camera.publish(status='on', wanted=True, owned=False, running=True, detail='Nobody is in view.')
    assert 'started outside the app' in window.camera_button.toolTip() and not window.stop_all_button.isEnabled()
    saved = lambda: [call[1] for call in controller.calls if isinstance(call, tuple) and call[0] == 'save_settings']
    window.camera_launch_checkbox.click()
    assert saved() == [{'camera_on_launch': False}]
    window._allow_close = True
    window.close()


def test_how_lively_she_is_and_her_desktop_options_are_saved_the_moment_they_change(app):
    controller = FakeController()
    window = ControlCenter(controller)
    assert window.liveliness_buttons['lively'].isChecked()                      # the default
    assert window.body_aside_checkbox.isChecked() and not window.body_launch_checkbox.isChecked()
    saved = lambda: [call[1] for call in controller.calls if isinstance(call, tuple) and call[0] == 'save_settings']
    assert saved() == []                                                        # showing saved values saves nothing
    window.liveliness_buttons['playful'].click()
    assert saved()[-1] == {'liveliness': 'playful'}
    window.body_launch_checkbox.click()
    window.body_aside_checkbox.click()
    assert saved()[-2:] == [{'desktop_on_launch': True}, {'step_aside': False}]
    window.render_state(controller.snapshot())
    assert window.liveliness_buttons['playful'].isChecked() and window.body_launch_checkbox.isChecked()
    assert not window.body_aside_checkbox.isChecked() and len(saved()) == 3     # re-rendering does not save again
    assert window.clock_label.text()
    window._allow_close = True
    window.close()


def test_a_chat_reminder_flashes_the_taskbar_unless_chat_is_already_in_front(window, monkeypatch):
    from rin_app import window as window_module
    ui, controller = window
    alerts = []
    monkeypatch.setattr(window_module, 'QApplication', type('App', (), {'alert': staticmethod(alerts.append)}))
    controller.chat.message.emit({'role': 'rin', 'text': 'An ordinary reply.'})
    assert alerts == []
    controller.chat.message.emit({'role': 'notice', 'text': 'Hey, reminder: stretch'})
    assert alerts == [ui]                                           # the Dashboard was showing
    assert ui.chat_page.transcript[-1] == {'role': 'notice', 'text': 'Hey, reminder: stretch'}
    ui.set_page(ui.CHAT)
    monkeypatch.setattr(ui, 'isActiveWindow', lambda: True)
    assert ui.chat_in_front()
    controller.chat.message.emit({'role': 'notice', 'text': 'Hey, reminder: tea'})
    assert alerts == [ui]                                           # already reading it
    ui.set_page(ui.DASHBOARD)
    assert not ui.chat_in_front()
