"""Explicit, train-fitted lossy category grouping shared by both tabular models."""
from copy import deepcopy
import pandas as pd
from .schemas import CategoryGrouping

# A fixed optional representation, not an assertion that subgroups are equivalent.
# It deliberately loses geographic/ethnic granularity; nonresponse labels stay separate.
MANUAL_MAPPINGS = {
    'mimic_race_broad_v1': {
        'column': 'race',
        'mapping': {
            **{v: 'HISPANIC OR LATINO' for v in (
                'HISPANIC/LATINO - PUERTO RICAN', 'HISPANIC/LATINO - DOMINICAN',
                'HISPANIC/LATINO - SALVADORAN', 'HISPANIC/LATINO - MEXICAN',
                'HISPANIC/LATINO - GUATEMALAN', 'HISPANIC/LATINO - CUBAN',
                'HISPANIC/LATINO - COLUMBIAN', 'HISPANIC/LATINO - HONDURAN',
                'HISPANIC/LATINO - CENTRAL AMERICAN', 'SOUTH AMERICAN', 'HISPANIC OR LATINO')},
            **{v: 'BLACK/AFRICAN AMERICAN' for v in (
                'BLACK/AFRICAN AMERICAN', 'BLACK/CAPE VERDEAN', 'BLACK/HAITIAN', 'BLACK/AFRICAN')},
            **{v: 'ASIAN' for v in ('ASIAN', 'ASIAN - CHINESE', 'ASIAN - ASIAN INDIAN',
                                   'ASIAN - KOREAN', 'ASIAN - SOUTH EAST ASIAN')},
            **{v: 'WHITE' for v in ('WHITE', 'WHITE - RUSSIAN', 'WHITE - BRAZILIAN',
                                   'WHITE - OTHER EUROPEAN', 'WHITE - EASTERN EUROPEAN')},
        },
        'information_loss': 'Broad administrative race labels remove national-origin and subgroup distinctions; they do not imply clinical or cultural equivalence.',
    }
}


def protected_label(value):
    value = str(value).strip().upper()
    return value in ('OTHER', 'NA', 'N/A', 'NULL', 'MISSING', 'NOT KNOWN', 'NOT APPLICABLE') or any(token in value for token in (
        'UNKNOWN', 'DECLIN', 'UNABLE TO OBTAIN', 'NOT SPECIFIED', 'NOT REPORTED',
        'REFUSED', 'NO RESPONSE', 'NOT AVAILABLE', 'UNSPECIFIED'))


def validate_grouping(specifications, feature_types):
    specifications = [CategoryGrouping.model_validate(s.model_dump() if hasattr(s, 'model_dump') else s)
                      for s in specifications]
    seen = set()
    for spec in specifications:
        if spec.column in seen or feature_types.get(spec.column) != 'categorical':
            raise ValueError('Grouping requires distinct supported categorical columns.')
        seen.add(spec.column)
        if spec.method == 'manual':
            if spec.manual_mapping not in MANUAL_MAPPINGS or MANUAL_MAPPINGS[spec.manual_mapping]['column'] != spec.column:
                raise ValueError('Manual grouping requires a registered mapping for this column.')
        elif spec.manual_mapping is not None:
            raise ValueError('A manual mapping is valid only with method manual.')
    return specifications


class CategoryGrouper:
    def __init__(self, feature_types, specifications=()):
        self.feature_types = dict(feature_types)
        self.specifications = validate_grouping(specifications, feature_types)
        self.mappings, self.details = {}, {}

    def fit(self, train):
        self.mappings, self.details = {}, {}
        for spec in self.specifications:
            observed = train[spec.column].dropna().astype(str)
            counts = observed.value_counts()
            mapping = {str(v): str(v) for v in counts.index}
            bucket = None
            if spec.method == 'frequency':
                bucket = '__GROUPED_OTHER__'
                while bucket in mapping:
                    bucket += '_'
                rare = [v for v,n in counts.items() if not protected_label(v) and
                        (n < spec.min_count or n / max(1, len(observed)) < spec.min_proportion)]
                for v in rare:
                    mapping[v] = bucket
                # Never introduce an untrained output label solely for held-out data.
                if not rare:
                    bucket = None
            elif spec.method == 'manual':
                fixed = MANUAL_MAPPINGS[spec.manual_mapping]['mapping']
                mapping = {v: v if protected_label(v) else fixed.get(v,v) for v in mapping}
            changed = [v for v,target in mapping.items() if v != target]
            self.mappings[spec.column] = mapping
            self.details[spec.column] = {
                **spec.model_dump(), 'original_training_categories': len(mapping),
                'grouped_training_categories': len(set(mapping.values())),
                'combined_original_categories': len(changed), 'changed_categories': changed,
                'retained_original_categories': len(mapping)-len(changed),
                'training_observed_count': len(observed), 'training_counts': {str(k):int(v) for k,v in counts.items()},
                'other_label': bucket, 'original_to_grouped': mapping,
                'unseen_policy': ('Unseen substantive labels map to the trained pooled bucket; protected labels remain distinct and unknown.'
                                  if bucket else 'Fixed mappings apply only if the target was learned on training data; otherwise unseen labels remain unknown.'),
                'information_loss': (MANUAL_MAPPINGS[spec.manual_mapping]['information_loss'] if spec.method=='manual' else
                                     'Distinct rare labels become indistinguishable; generated records stay grouped and are never disaggregated.' if changed else 'No categories were combined.'),
            }
        return self

    def transform(self, frame):
        result = frame.copy()
        for column, mapping in self.mappings.items():
            detail = self.details[column]
            targets = set(mapping.values())
            fixed = MANUAL_MAPPINGS[detail['manual_mapping']]['mapping'] if detail['method']=='manual' else {}
            def apply(value):
                if pd.isna(value):
                    return value
                value = str(value)
                if value in mapping:
                    return mapping[value]
                if protected_label(value):
                    return value
                if value in targets:
                    return value
                target = fixed.get(value)
                if target in targets:
                    return target
                return detail['other_label'] or value
            result[column] = result[column].map(apply)
        return result

    def to_dict(self):
        return {'specifications':[s.model_dump() for s in self.specifications],
                'mappings':deepcopy(self.mappings), 'details':deepcopy(self.details),
                'fit_scope':'training only; denominator for proportions is observed training cells',
                'generated_representation':'grouped labels; no inverse reconstruction of original subcategories'}

    @classmethod
    def from_dict(cls, data, feature_types):
        instance = cls(feature_types, data.get('specifications', []))
        instance.mappings = deepcopy(data.get('mappings', {}))
        instance.details = deepcopy(data.get('details', {}))
        return instance
