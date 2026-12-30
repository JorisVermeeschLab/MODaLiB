import csv
import os

import pandas as pd


ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
COLUMN = 'ichorcna_tf'  # Between 0 and 1, empty if not available


# Tumour fractions of each sample
sheet = pd.read_excel(os.path.join(ROOT, 'data', 'Metadata_EMseqsamples.xlsx'), sheet_name='IchorCNA')
sheet['id'] = sheet['Gccode'].astype(str).str.strip()
values = {}
for sample, group in sheet.groupby('id'):
    values[sample] = set(pd.to_numeric(group['tf decimal'], errors='coerce').dropna())

# Add the column to the sample sheets, and leave the rest unchanged
for name in ('samples', 'pregnant_controls'):
    path = os.path.join(ROOT, 'config', f'{name}.csv')
    with open(path, newline='') as f:
        lines = f.read().splitlines(keepends=True)
    header = next(csv.reader([lines[0]]))
    if COLUMN in header:
        print(f'{name}: column already there, file left unchanged')
        continue

    out = []
    missing = []
    for k, line in enumerate(lines):
        body = line.rstrip('\r\n')
        end_of_line = line[len(body):]
        if k == 0:
            field = COLUMN
        else:
            sample = next(csv.reader([body]))[header.index('sample_id')]
            tfs = values.get(sample, set())
            if len(tfs) > 1:
                raise ValueError(f'{sample}: several ichorCNA values {tfs}')
            if len(tfs) == 1:
                field = repr(float(list(tfs)[0]))
            else:
                field = ''
                missing.append(sample)
        out.append(f'{body},{field}{end_of_line}')

    with open(path, 'w', newline='') as f:
        f.write(''.join(out))
    print(f'{name}: {len(lines) - 1} samples, {len(missing)} without value {missing}')
