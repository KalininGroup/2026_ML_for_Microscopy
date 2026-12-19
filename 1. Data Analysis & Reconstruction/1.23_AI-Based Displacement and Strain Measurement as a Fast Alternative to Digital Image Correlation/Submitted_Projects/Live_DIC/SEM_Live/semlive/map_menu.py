"""Frame-aware map selectors. Map IDs stay compatible with saved views and CLI."""
import tkinter as tk
from tkinter import ttk
import numpy as np
from .display import LAYERS

GROUPS = (
    ('Displacement', ((11, 12, 9, 10), (25, 26))),
    ('Strain', ((1, 2, 3, 0, 16, 13, 14), (22, 23, 24, 21, 20), (29, 32))),
    ('Quality & diagnostics', ((4, 5, 6, 18, 19), (7, 8, 17, 30), (27, 28, 31))),
)
REFERENCE = 15


def available(fields):
    ids = {REFERENCE}
    if fields is None:
        return ids
    ids.update(range(15))
    ids.add(16)
    for i, key in [(17, 'step_confidence'), (18, 'visual_score'), (19, 'visual_both')]:
        if key in fields:
            ids.add(i)
    if all(k in fields for k in ('uv', 'valid', 'flags', 'total_ok', 'scan_state')):
        ids.add(32)
    if 'dic_shear' not in fields:
        return ids
    def finite(key):
        return key in fields and np.isfinite(fields[key]).any()
    if finite('dic_uv'):
        ids.update((25, 26))
    if finite('dic_score'):
        ids.add(27)
    if finite('dic_shear'):
        ids.add(21)
        if 'dic_strain' in fields:
            ids.update((22, 23, 24))
        for mode, key in [(20, 'dic_checked'), (28, 'dic_stable')]:
            if key in fields and np.any(fields[key] & np.isfinite(fields['dic_shear'])):
                ids.add(mode)
    if finite('checked_confidence'):
        ids.add(30)
        if np.any(fields.get('s1_checked', False)):
            ids.add(29)
    if finite('period_residual_shear'):
        ids.add(31)
    return ids


class MapMenu:
    def __init__(self, bar, initial, changed):
        self.preferred = LAYERS.index(initial) if initial else 0
        self.active = tk.IntVar(bar, REFERENCE)
        self.changed = changed
        self.ids = None
        self.menus = []
        for title, sections in GROUPS:
            button = ttk.Menubutton(bar, text=title)
            menu = tk.Menu(button, tearoff=False)
            button.configure(menu=menu)
            button.pack(side='left', padx=(0, 4))
            self.menus.append((button, menu, sections))
        ttk.Button(bar, text='Reference', command=lambda: self.choose(REFERENCE)).pack(side='left')
        self.update(None)

    def current(self):
        return self.active.get()

    def choose(self, mode):
        self.preferred = mode
        self.active.set(mode)
        self.changed()

    def update(self, fields):
        ids = available(fields)
        if ids == self.ids:
            return False
        self.ids = ids
        for button, menu, sections in self.menus:
            menu.delete(0, 'end')
            for section in sections:
                visible = [i for i in section if i in ids]
                if visible and menu.index('end') is not None:
                    menu.add_separator()
                for i in visible:
                    menu.add_radiobutton(label=LAYERS[i], variable=self.active, value=i,
                                         command=lambda mode=i: self.choose(mode))
            button.configure(state='disabled' if menu.index('end') is None else 'normal')
        # Never silently substitute another estimator. Restore the user's map when it returns.
        previous = self.current()
        self.active.set(self.preferred if self.preferred in ids else REFERENCE)
        return self.current() != previous

