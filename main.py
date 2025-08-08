from pyspark.sql import SparkSession
from modules import (
    DataIngestionSystem, DataValidationModule, DataTransformationModule,
    DataQualityFramework, TourismMetadataManager, TouristProfileSystem,
    DestinationCatalog, BookingManagement, RevenueAnalytics,
    SeasonalTrendsAnalysis, CustomerSegmentation, LoyaltyProgramAnalytics,
    GeoSpatialAnalysis, TourismImpactAssessment, PartnerManagement,
    OperationalAnalytics, RealTimeDashboarding, ReportGeneration,
    DataExportSystem, AuditLogging
)
import json
import argparse
from typing import Dict, Any

class TourismPlatform:
    def __init__(self):
        self.spark = self._initialize_spark()
        self.modules = self._initialize_modules()
        
    def _initialize_spark(self):
        """Initialize and configure Spark session"""
        return SparkSession.builder \
            .appName("TourismAnalyticsPlatform") \
            .config("spark.sql.shuffle.partitions", "100") \
            .config("spark.executor.memory", "8g") \
            .config("spark.driver.memory", "4g") \
            .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.3.0") \
            .getOrCreate()

    def _initialize_modules(self) -> Dict[int, Any]:
        """Initialize all platform modules"""
        return {
            1: DataIngestionSystem(self.spark),
            2: DataValidationModule(self.spark),
            3: DataTransformationModule(self.spark),
            4: DataQualityFramework(self.spark),
            5: TourismMetadataManager(self.spark),
            6: TouristProfileSystem(self.spark),
            7: DestinationCatalog(self.spark),
            8: BookingManagement(self.spark),
            9: RevenueAnalytics(self.spark),
            10: SeasonalTrendsAnalysis(self.spark),
            11: CustomerSegmentation(self.spark),
            12: LoyaltyProgramAnalytics(self.spark),
            13: GeoSpatialAnalysis(self.spark),
            14: TourismImpactAssessment(self.spark),
            15: PartnerManagement(self.spark),
            16: OperationalAnalytics(self.spark),
            17: RealTimeDashboarding(self.spark),
            18: ReportGeneration(self.spark),
            19: DataExportSystem(self.spark),
            20: AuditLogging(self.spark)
        }

    def execute_module(self, module_id: int, params: Dict) -> Any:
        """Execute a specific module with given parameters"""
        if module_id not in self.modules:
            raise ValueError(f"Invalid module ID: {module_id}. Must be between 1-20")
        return self.modules[module_id].execute(params)

    def execute_pipeline(self, pipeline_config: str) -> Dict:
        """Execute a sequence of modules defined in a pipeline configuration"""
        try:
            with open(pipeline_config) as f:
                pipeline = json.load(f)
        except Exception as e:
            raise ValueError(f"Failed to load pipeline config: {str(e)}")

        results = {}
        current_data = None

        for step in pipeline:
            module_id = step['module']
            params = step.get('params', {})
            
            if current_data is not None:
                params['dataframe'] = current_data
            
            self._log_pipeline_step(module_id, params)
            result = self.execute_module(module_id, params)
            
            if 'dataframe' in params:
                current_data = result
            
            results[module_id] = {
                'result': result,
                'params': params
            }
        
        return results

    def _log_pipeline_step(self, module_id: int, params: Dict):
        """Log pipeline execution details"""
        module_name = self.modules[module_id].__class__.__name__
        print(f"\nExecuting Module {module_id}: {module_name}")
        print(f"Parameters: {json.dumps(params, indent=2, default=str)}")

    def shutdown(self):
        """Cleanup resources"""
        self.spark.stop()

def main():
    parser = argparse.ArgumentParser(description="Tourism Analytics Platform")
    parser.add_argument('--module', type=int, help='Module ID to execute (1-20)')
    parser.add_argument('--params', type=str, help='JSON string of module parameters')
    parser.add_argument('--pipeline', type=str, help='Path to pipeline configuration JSON file')
    args = parser.parse_args()

    platform = TourismPlatform()
    
    try:
        if args.pipeline:
            # Execute pipeline workflow
            results = platform.execute_pipeline(args.pipeline)
            print("\nPipeline Execution Results:")
            for module_id, result in results.items():
                print(f"\nModule {module_id} Result:")
                print(json.dumps(result, indent=2, default=str))
        
        elif args.module and args.params:
            # Execute single module
            try:
                params = json.loads(args.params)
            except json.JSONDecodeError:
                raise ValueError("Invalid JSON parameters provided")
            
            result = platform.execute_module(args.module, params)
            print(f"\nModule {args.module} Execution Result:")
            print(json.dumps(result, indent=2, default=str))
        
        else:
            print("Please specify either --module with --params or --pipeline")
            parser.print_help()
    
    except Exception as e:
        print(f"\nError during execution: {str(e)}")
    
    finally:
        platform.shutdown()

if __name__ == "__main__":
    main()