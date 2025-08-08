class DataValidationModule(BaseModule):
    
    def _initialize(self):
        self.validation_rules = {
            'not_null': self._validate_not_null,
            'unique': self._validate_unique,
            'range': self._validate_range,
            'regex': self._validate_regex,
            'schema': self._validate_schema
        }
    
    def execute(self, params):
        df = params['dataframe']
        rules = params['rules']
        
        self._log_execution(f"Validating dataframe with {len(rules)} rules")
        
        results = []
        for rule in rules:
            rule_type = rule['type']
            if rule_type not in self.validation_rules:
                continue
            result = self.validation_rules[rule_type](df, rule)
            results.append(result)
        
        return {
            'validation_results': results,
            'is_valid': all(r['is_valid'] for r in results)
        }
    
    def _validate_not_null(self, df, rule):
        col_name = rule['column']
        null_count = df.filter(col(col_name).isNull()).count()
        return {
            'rule': 'not_null',
            'column': col_name,
            'is_valid': null_count == 0,
            'invalid_count': null_count
        }
    
    def _validate_unique(self, df, rule):
        col_name = rule['column']
        total_count = df.count()
        distinct_count = df.select(col_name).distinct().count()
        return {
            'rule': 'unique',
            'column': col_name,
            'is_valid': total_count == distinct_count,
            'duplicate_count': total_count - distinct_count
        }
    
    def _validate_range(self, df, rule):
        col_name = rule['column']
        min_val = rule.get('min')
        max_val = rule.get('max')
        
        condition = []
        if min_val is not None:
            condition.append(col(col_name) >= min_val)
        if max_val is not None:
            condition.append(col(col_name) <= max_val)
            
        if not condition:
            return {
                'rule': 'range',
                'column': col_name,
                'is_valid': True,
                'invalid_count': 0
            }
            
        invalid_count = df.filter(~reduce(lambda a, b: a & b, condition)).count()
        return {
            'rule': 'range',
            'column': col_name,
            'is_valid': invalid_count == 0,
            'invalid_count': invalid_count
        }
    
    def _validate_regex(self, df, rule):
        col_name = rule['column']
        pattern = rule['pattern']
        invalid_count = df.filter(~col(col_name).rlike(pattern)).count()
        return {
            'rule': 'regex',
            'column': col_name,
            'is_valid': invalid_count == 0,
            'invalid_count': invalid_count
        }
    
    def _validate_schema(self, df, rule):
        expected_schema = StructType.fromJson(rule['schema'])
        current_schema = df.schema
        
        mismatches = []
        for expected_field, current_field in zip(expected_schema, current_schema):
            if expected_field != current_field:
                mismatches.append({
                    'expected': str(expected_field),
                    'actual': str(current_field)
                })
        
        return {
            'rule': 'schema',
            'is_valid': len(mismatches) == 0,
            'mismatches': mismatches
        }