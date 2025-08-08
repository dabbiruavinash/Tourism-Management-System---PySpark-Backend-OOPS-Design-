class TourismMetadataManager(BaseModule):
    
    def _initialize(self):
        self.metadata_schema = StructType([
            StructField("entity_type", StringType(), False),
            StructField("entity_id", StringType(), False),
            StructField("metadata_key", StringType(), False),
            StructField("metadata_value", StringType(), True),
            StructField("created_at", TimestampType(), False),
            StructField("updated_at", TimestampType(), True)
        ])
        self.metadata_df = self.spark.createDataFrame([], self.metadata_schema)
    
    def execute(self, params):
        action = params['action']
        
        if action == 'store':
            return self._store_metadata(params)
        elif action == 'retrieve':
            return self._retrieve_metadata(params)
        elif action == 'search':
            return self._search_metadata(params)
        elif action == 'delete':
            return self._delete_metadata(params)
        else:
            raise ValueError(f"Unknown action: {action}")
    
    def _store_metadata(self, params):
        entity_type = params['entity_type']
        entity_id = params['entity_id']
        metadata = params['metadata']
        
        now = datetime.datetime.now()
        rows = []
        for key, value in metadata.items():
            rows.append((
                entity_type,
                entity_id,
                key,
                str(value),
                now,
                now
            ))
        
        new_metadata = self.spark.createDataFrame(rows, self.metadata_schema)
        
        # Remove existing metadata for this entity if it exists
        self.metadata_df = self.metadata_df.filter(
            ~((col("entity_type") == entity_type) & (col("entity_id") == entity_id))
        )
        
        # Add new metadata
        self.metadata_df = self.metadata_df.union(new_metadata)
        return True
    
    def _retrieve_metadata(self, params):
        entity_type = params['entity_type']
        entity_id = params['entity_id']
        
        metadata = self.metadata_df.filter(
            (col("entity_type") == entity_type) & 
            (col("entity_id") == entity_id)
        ).collect()
        
        result = {}
        for row in metadata:
            result[row.metadata_key] = row.metadata_value
        return result
    
    def _search_metadata(self, params):
        query = params.get('query', {})
        
        df = self.metadata_df
        for key, value in query.items():
            if key in ['entity_type', 'entity_id', 'metadata_key']:
                df = df.filter(col(key) == value)
            else:
                df = df.filter(
                    (col("metadata_key") == key) & 
                    (col("metadata_value") == str(value))
                )
        
        results = {}
        for row in df.collect():
            entity_key = f"{row.entity_type}_{row.entity_id}"
            if entity_key not in results:
                results[entity_key] = {}
            results[entity_key][row.metadata_key] = row.metadata_value
        
        return results
    
    def _delete_metadata(self, params):
        entity_type = params['entity_type']
        entity_id = params.get('entity_id')
        keys = params.get('keys')
        
        if entity_id is None and keys is None:
            # Delete all metadata for this entity type
            self.metadata_df = self.metadata_df.filter(
                col("entity_type") != entity_type
            )
        elif keys is None:
            # Delete all metadata for this specific entity
            self.metadata_df = self.metadata_df.filter(
                ~((col("entity_type") == entity_type) & 
                 (col("entity_id") == entity_id))
            )
        else:
            # Delete specific keys for this entity
            self.metadata_df = self.metadata_df.filter(
                ~((col("entity_type") == entity_type) & 
                 (col("entity_id") == entity_id) & 
                 col("metadata_key").isin(keys))
            )
        return True