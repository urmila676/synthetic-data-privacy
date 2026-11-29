"""Shared, conservative semantic type inference for tabular CSV data."""
import re
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype, is_datetime64_any_dtype
from sdv.metadata import SingleTableMetadata


def infer_column(series, name):
    values = series.dropna()
    name = re.sub(r'([a-z])([A-Z])', r'\1_\2', str(name)).lower()
    tokens = set(re.findall(r'[a-z0-9]+', name))
    compact = ''.join(re.findall(r'[a-z0-9]+', name))
    if values.empty:
        return 'categorical', 'All values missing; type uncertain.'
    text = values.astype(str).str.strip()
    unique = values.nunique()
    numeric = is_numeric_dtype(series)
    if is_bool_dtype(series):
        return 'boolean', ''
    if tokens & {'id', 'identifier', 'uuid', 'guid'} or compact.endswith(('userid','customerid','employeeid','recordid','studentid','patientid')):
        return 'id', '' if unique == len(values) else 'Identifier contains repeated values; review if needed.'
    if is_datetime64_any_dtype(series):
        return 'datetime', ''
    date_pattern = text.str.match(r'^\d{4}[-/]\d{1,2}[-/]\d{1,2}|^\d{1,2}[-/]\d{1,2}[-/]\d{4}')
    if not numeric and date_pattern.all() and pd.to_datetime(text, errors='coerce', format='mixed').notna().all():
        return 'datetime', ''
    if tokens & {'email','phone','mobile','address','name','postcode','zipcode','ssn','passport','aadhaar'}:
        return 'categorical', 'Potential personal information; remove or de-identify before sharing or training.'
    if tokens & {'class','category','status','type','grade','level','rating','gender','sex','code','flag','label','group','survived','attrition'} or compact in {'pclass','passengerclass'}:
        return 'categorical', ''
    if numeric:
        if tokens & {'age','salary','income','fare','price','cost','amount','temperature','voltage','current','power','weight','height','distance','duration','count','quantity','score','experience','year','years','balance','revenue','pressure','speed'}:
            return 'numerical', ''
        if unique <= 2 and set(values.unique()).issubset({0, 1}):
            return 'categorical', ''
        if unique <= 10 and unique / len(values) <= .25 and (values % 1 == 0).all():
            return 'categorical', 'Few repeated integer values; may instead be a numerical measurement.'
        return 'numerical', 'Unique numeric values may be identifiers; review if appropriate.' if unique == len(values) else ''
    if set(text.str.lower().unique()).issubset({'true','false'}):
        return 'categorical', 'Text boolean labels preserved as categories.'
    if text.str.fullmatch(r'[^@\s]+@[^@\s]+\.[^@\s]+').all():
        return 'categorical', 'Potential email addresses; remove or de-identify before training.'
    return 'categorical', 'High-cardinality text; may contain identifiers or personal information.' if unique == len(values) else ''


def detect_metadata(df):
    columns = {name: {'sdtype': infer_column(df[name], name)[0]} for name in df.columns}
    return SingleTableMetadata.load_from_dict({'columns': columns})
