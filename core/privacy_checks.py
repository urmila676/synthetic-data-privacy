"""Local disclosure indicators; not a formal anonymity guarantee."""
import re
import numpy as np
import pandas as pd


def sensitive_fields(df):
    result = {}
    for c in df:
        name = re.sub(r'([a-z])([A-Z])', r'\1_\2', str(c)).lower()
        tokens = set(re.findall(r'[a-z0-9]+', name))
        s = df[c].dropna().astype(str).str.strip().head(2000)
        if tokens & {'id','identifier','uuid','guid','email','phone','mobile','passport','aadhaar','ssn','address','name','iban','pan'} or name in {'fullname','firstname','lastname','patientid','customerid','employeeid','studentid','accountnumber','creditcard'} or (not s.empty and s.str.fullmatch(r'[^@\s]+@[^@\s]+\.[^@\s]+').mean() >= .8):
            result[c] = 'Possible direct identifier'
    return result


def masked(df, fields):
    out = df.copy()
    for c in fields:
        if c in out: out[c] = '[hidden]'
    return out


def prepare(df, excluded, groups):
    out = df.drop(columns=excluded, errors='ignore').copy()
    for c in groups:
        if c in out:
            v = pd.to_numeric(out[c], errors='coerce')
            out[c] = v.map(lambda x: f'{int(np.floor(x/10)*10)}–{int(np.floor(x/10)*10+9)}' if pd.notna(x) and np.isfinite(x) else None)
    return out.dropna(axis=1, how='all')


def group_risk(df, cols):
    if not cols: return None
    sizes = df.groupby(cols, dropna=False, observed=True)[cols[0]].transform('size')
    return {'unique': int((sizes==1).sum()), 'small': int((sizes<5).sum()), 'total':len(df)}


def release_check(real, synth, original, fields, metadata, seed=42):
    cols = list(real.columns)
    # Hash full rows, then verify hash candidates by exact tuple membership.
    def rows(df):
        return df[cols].astype(object).where(df[cols].notna(), None).itertuples(index=False, name=None)
    originals = set(rows(real))
    exact = sum(r in originals for r in rows(synth))
    # Bounded mixed-type distance: average normalized numeric difference and categorical mismatch.
    # Sample generated records only; all original records are searched.
    n = min(len(synth), 500, max(1, 5_000_000//max(1,len(real)*len(cols))))
    sample = synth.sample(n=n, random_state=seed)
    distances = np.zeros((n,len(real)), dtype=np.float32)
    for c in cols:
        typ = metadata['columns'][c]['sdtype']
        if typ in ('numerical','datetime'):
            if typ=='datetime':
                a=pd.to_datetime(real[c],errors='coerce'); b=pd.to_datetime(sample[c],errors='coerce'); a=a.astype('int64').where(a.notna(),np.nan); b=b.astype('int64').where(b.notna(),np.nan)
            else: a=pd.to_numeric(real[c],errors='coerce'); b=pd.to_numeric(sample[c],errors='coerce')
            a=a.to_numpy(dtype=float); b=b.to_numpy(dtype=float)
            finite=a[np.isfinite(a)]; span=np.ptp(finite) if len(finite) else 0
            d=np.minimum(np.abs(b[:,None]-a[None,:])/(span or 1),1); d=np.where(np.isnan(d),1,d); d[np.isnan(b)[:,None]&np.isnan(a)[None,:]]=0
        else:
            a=real[c].astype('string').fillna('<missing>').to_numpy(); b=sample[c].astype('string').fillna('<missing>').to_numpy(); d=(b[:,None]!=a[None,:])
        distances += d
    near=int((distances.min(axis=1)/len(cols)<=.05).sum())
    overlap={}
    for c in fields:
        if c in synth:
            vals=set(original[c].dropna().astype(str).str.strip().str.casefold()); overlap[c]=int(synth[c].dropna().astype(str).str.strip().str.casefold().isin(vals).sum())
    return {'exact':exact,'total':len(synth),'near':near,'checked':n,'overlap':overlap,'excluded':[c for c in fields if c not in synth]}


def demo_data():
    r=np.random.default_rng(42); n=600; age=r.integers(18,85,n); dept=r.choice(['General','Cardiology','Orthopedics'],n)
    return {'Healthcare (fictional)':pd.DataFrame({'patient_id':[f'DEMO-{i:04}' for i in range(n)],'email':[f'patient{i}@example.invalid' for i in range(n)],'age':age,'department':dept,'city':r.choice(['City A','City B','City C'],n),'days_in_care':r.integers(1,12,n),'medical_cost':(age*35+r.integers(500,4000,n)).astype(int)}), 'Banking (fictional)':pd.DataFrame({'account_id':[f'DEMO-{i}' for i in range(n)],'account_type':r.choice(['Savings','Current'],n),'amount':r.integers(100,50000,n),'channel':r.choice(['Online','Branch','ATM'],n)}),'Education (fictional)':pd.DataFrame({'student_id':[f'DEMO-{i}' for i in range(n)],'attendance':r.integers(50,101,n),'score':r.integers(35,101,n),'course':r.choice(['Science','Arts','Commerce'],n)})}
