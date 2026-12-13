#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build-time data runtime check, using temporary synthetic data only."""
import json
from pathlib import Path
import platform
import tempfile


def check():
    import gi
    import numpy as np
    import openpyxl
    import pandas as pd
    import pyarrow
    import scipy
    from synthetic import generate
    frame=pd.DataFrame({'code':pd.Series(['001','002',None],dtype='string'),
                        'value':pd.Series([1,None,3],dtype='Int64'),
                        'flag':pd.Series([True,None,False],dtype='boolean'),
                        'date':pd.to_datetime(['2026-01-01',None,'2026-02-01'])})
    with tempfile.TemporaryDirectory(prefix='mighty-runtime-qa-') as tmp:
        file=Path(tmp)/'fixture.parquet';frame.to_parquet(file,index=False,engine='pyarrow')
        pd.testing.assert_frame_equal(frame,pd.read_parquet(file,engine='pyarrow'))
        file=Path(tmp)/'fixture.xlsx';frame.to_excel(file,index=False,engine='openpyxl')
        restored=pd.read_excel(file,engine='openpyxl',dtype={'code':'string'})
        assert list(restored)==list(frame) and len(restored)==len(frame)
        assert restored['code'].iloc[0]=='001' and restored['value'].isna().sum()==1
    sample = generate(frame[['value', 'flag']], 12, seed=42)
    assert len(sample.frame) == 12 and sample.report['algorithm'] == 'gaussian-copula'
    assert sample.report['quality']['reference_rows'] == len(frame)
    return {'status':'PASS','python':platform.python_version(),'pandas':pd.__version__,
            'numpy':np.__version__,'pyarrow':pyarrow.__version__,'openpyxl':openpyxl.__version__,
            'scipy':scipy.__version__, 'scientific_cpu_generation':'PASS',
            'gi_import':'PASS','parquet_nullable_roundtrip':'PASS','excel_roundtrip':'PASS'}


if __name__=='__main__':print(json.dumps(check(),indent=2))
