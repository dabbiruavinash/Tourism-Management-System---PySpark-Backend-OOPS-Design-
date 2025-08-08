class DataQualityFramework(BaseModule):
    
    def _initialize(self):
        self.metrics = {
            'completeness': self._calculate_completeness,
            'uniqueness': self._calculate_uniqueness,
            'timeliness': self._calculate_timeliness,
            'validity': self._calculate_validity,
            'consistency': self._calculate_consistency,
            'accuracy': self._calculate_accuracy
        }
    
    def execute(self, params):
        df = params['dataframe']
        quality_metrics = params.get('metrics', list(self.metrics.keys()))
        
        self._log_execution(f"Calculating {len(quality_metrics)} data quality metrics")
        
        results = {}
        for metric in quality_metrics:
            if metric in self.metrics:
                results[metric] = self.metrics[metric](df, params.get(metric, {}))
        
        return {
            'quality_metrics': results,
            'overall_score': sum(results.values()) / len(results) if results else 0
        }
    
    def _calculate_completeness(self, df, params):
        cols = params.get('columns', df.columns)
        total_cells = df.count() * len(cols)
        if total_cells == 0:
            return 1.0
        
        null_counts = [df.filter(col(c).isNull()).count() for c in cols]
        missing_cells = sum(null_counts)
        return 1 - (missing_cells / total_cells)
    
    def _calculate_uniqueness(self, df, params):
        cols = params.get('columns', df.columns)
        if not cols:
            return 1.0
        
        uniqueness_scores = []
        for col_name in cols:
            total = df.count()
            if total == 0:
                uniqueness_scores.append(1.0)
                continue
            distinct = df.select(col_name).distinct().count()
            uniqueness_scores.append(distinct / total)
        
        return sum(uniqueness_scores) / len(uniqueness_scores)
    
    def _calculate_timeliness(self, df, params):
        time_col = params.get('time_column')
        if not time_col:
            return 1.0
        
        current_time = datetime.datetime.now()
        max_time = df.agg(max(col(time_col))).first()[0]
        if not max_time:
            return 1.0
        
        time_diff = (current_time - max_time).total_seconds()
        max_allowed_diff = params.get('max_allowed_seconds', 86400)  # default 1 day
        return max(0, 1 - (time_diff / max_allowed_diff))
    
    def _calculate_validity(self, df, params):
        rules = params.get('rules', [])
        if not rules:
            return 1.0
        
        validation_module = DataValidationModule()
        validation_result = validation_module.execute({
            'dataframe': df,
            'rules': rules
        })
        
        if not validation_result['validation_results']:
            return 1.0
        
        valid_results = [r['is_valid'] for r in validation_result['validation_results']]
        return sum(valid_results) / len(valid_results)
    
    def _calculate_consistency(self, df, params):
        consistency_checks = params.get('checks', [])
        if not consistency_checks:
            return 1.0
        
        passed_checks = 0
        for check in consistency_checks:
            condition = check['condition']
            expected = check['expected']
            actual = df.filter(condition).count()
            if actual == expected:
                passed_checks += 1
        
        return passed_checks / len(consistency_checks)
    
    def _calculate_accuracy(self, df, params):
        accuracy_checks = params.get('checks', [])
        if not accuracy_checks:
            return 1.0
        
        accuracy_scores = []
        for check in accuracy_checks:
            reference_df = check['reference_data']
            join_cols = check['join_columns']
            compare_cols = check['compare_columns']
            
            joined = df.join(reference_df, join_cols, 'inner')
            if joined.count() == 0:
                accuracy_scores.append(0.0)
                continue
            
            matches = 0
            for col_name in compare_cols:
                col_a = f"{col_name}_a"
                col_b = f"{col_name}_b"
                temp = joined.withColumn(
                    f"{col_name}_match",
                    col(col_a) == col(col_b)
                )
                matches += temp.filter(col(f"{col_name}_match")).count()
            
            total_comparisons = joined.count() * len(compare_cols)
            accuracy_scores.append(matches / total_comparisons if total_comparisons > 0 else 1.0)
        
        return sum(accuracy_scores) / len(accuracy_scores) if accuracy_scores else 1.0
