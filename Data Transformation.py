class DataTransformationModule(BaseModule):
    
    def _initialize(self):
        self.transformations = {
            'rename': self._rename_columns,
            'cast': self._cast_types,
            'derive': self._derive_columns,
            'filter': self._filter_data,
            'aggregate': self._aggregate_data,
            'join': self._join_data,
            'pivot': self._pivot_data,
            'normalize': self._normalize_data,
            'encode': self._encode_data,
            'clean': self._clean_data
        }
    
    def execute(self, params):
        df = params['dataframe']
        transformations = params['transformations']
        
        self._log_execution(f"Applying {len(transformations)} transformations")
        
        for transform in transformations:
            transform_type = transform['type']
            if transform_type in self.transformations:
                df = self.transformations[transform_type](df, transform)
        
        return df
    
    def _rename_columns(self, df, transform):
        mapping = transform['mapping']
        for old_name, new_name in mapping.items():
            df = df.withColumnRenamed(old_name, new_name)
        return df
    
    def _cast_types(self, df, transform):
        mapping = transform['mapping']
        for col_name, new_type in mapping.items():
            df = df.withColumn(col_name, col(col_name).cast(new_type))
        return df
    
    def _derive_columns(self, df, transform):
        derivations = transform['derivations']
        for col_name, expr in derivations.items():
            df = df.withColumn(col_name, expr(expr))
        return df
    
    def _filter_data(self, df, transform):
        condition = transform['condition']
        return df.filter(condition)
    
    def _aggregate_data(self, df, transform):
        group_cols = transform['group_by']
        agg_exprs = transform['aggregations']
        return df.groupBy(group_cols).agg(*agg_exprs)
    
    def _join_data(self, df, transform):
        other_df = transform['other_df']
        join_type = transform.get('type', 'inner')
        join_condition = transform['condition']
        return df.join(other_df, join_condition, join_type)
    
    def _pivot_data(self, df, transform):
        pivot_col = transform['pivot_column']
        value_col = transform['value_column']
        group_cols = transform.get('group_by', [])
        pivot_values = transform.get('values', None)
        
        if pivot_values:
            return df.groupBy(group_cols).pivot(pivot_col, pivot_values).agg(first(value_col))
        else:
            return df.groupBy(group_cols).pivot(pivot_col).agg(first(value_col))
    
    def _normalize_data(self, df, transform):
        cols = transform['columns']
        method = transform.get('method', 'minmax')
        
        if method == 'minmax':
            for col_name in cols:
                min_val = df.agg(min(col(col_name))).first()[0]
                max_val = df.agg(max(col(col_name))).first()[0]
                df = df.withColumn(
                    col_name, 
                    (col(col_name) - min_val) / (max_val - min_val)
                )
        elif method == 'zscore':
            for col_name in cols:
                mean_val = df.agg(mean(col(col_name))).first()[0]
                std_val = df.agg(stddev(col(col_name))).first()[0]
                df = df.withColumn(
                    col_name,
                    (col(col_name) - mean_val) / std_val
                )
        return df
    
    def _encode_data(self, df, transform):
        cols = transform['columns']
        method = transform.get('method', 'onehot')
        
        if method == 'onehot':
            indexers = [StringIndexer(inputCol=col, outputCol=f"{col}_index") for col in cols]
            encoder = OneHotEncoder(
                inputCols=[f"{col}_index" for col in cols],
                outputCols=[f"{col}_encoded" for col in cols]
            )
            pipeline = Pipeline(stages=indexers + [encoder])
            return pipeline.fit(df).transform(df)
        elif method == 'label':
            indexer = StringIndexer(inputCol=cols[0], outputCol=f"{cols[0]}_encoded")
            return indexer.fit(df).transform(df)
        return df
    
    def _clean_data(self, df, transform):
        cols = transform.get('columns', df.columns)
        method = transform.get('method', 'fill_mean')
        
        if method == 'fill_mean':
            for col_name in cols:
                mean_val = df.agg(mean(col(col_name))).first()[0]
                df = df.na.fill({col_name: mean_val})
        elif method == 'fill_median':
            for col_name in cols:
                median_val = df.approxQuantile(col_name, [0.5], 0.01)[0]
                df = df.na.fill({col_name: median_val})
        elif method == 'drop':
            df = df.na.drop(subset=cols)
        elif method == 'fill_mode':
            for col_name in cols:
                mode_val = df.groupBy(col_name).count().orderBy('count', ascending=False).first()[0]
                df = df.na.fill({col_name: mode_val})
        return df