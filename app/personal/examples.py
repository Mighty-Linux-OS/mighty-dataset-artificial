# SPDX-License-Identifier: GPL-3.0-or-later
"""Small, invented related tables for the normal dataset workflow."""


def fictional_tables():
    import pandas as pd

    people = pd.DataFrame({
        'person_id': ['P001', 'P002', 'P003', 'P004', 'P005', 'P006'],
        'age': pd.array([24, 36, 48, None, 60, 72], dtype='Int64'),
        'group': ['A', 'B', 'A', 'B', 'A', 'B'],
        'enrolled': pd.to_datetime(['2025-01-05', '2025-01-12', '2025-02-02',
                                   '2025-02-16', '2025-03-09', '2025-03-23']),
    })
    visits = pd.DataFrame({
        'person_id': ['P001', 'P001', 'P002', 'P003', 'P003', 'P004', 'P005', 'P006'],
        'visit_id': ['V001', 'V002', 'V003', 'V004', 'V005', 'V006', 'V007', 'V008'],
        'score': [2.5, 3.0, 4.5, None, 1.5, 3.5, 5.0, 2.0],
        'completed': pd.array([True, True, False, True, None, True, False, True], dtype='boolean'),
    })
    return {'people': people, 'visits': visits}
