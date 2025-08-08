class SparkManager:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(SparkManager, cls).__new__(cls)
            cls._instance.spark = SparkSession.builder \
                .appName("TourismAnalyticsPlatform") \
                .config("spark.sql.shuffle.partitions", "100") \
                .config("spark.executor.memory", "8g") \
                .config("spark.driver.memory", "4g") \
                .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.3.0") \
                .getOrCreate()
        return cls._instance

# Base Module Abstract Class
class BaseModule(ABC):
    def __init__(self):
        self.spark = SparkManager().spark
        self.logger = self._configure_logger()
        self._initialize()

     def _configure_logger(self):
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        return logging.getLogger(self.__class__.__name__)
    
    @abstractmethod
    def _initialize(self):
        """Initialize module-specific configurations"""
        pass
    
    @abstractmethod
    def execute(self, params: Dict) -> Any:
        """Main execution method for the module"""
        pass
    
     def _log_execution(self, message: str):
        """Helper method for consistent logging"""
        self.logger.info(f"Executing {self.__class__.__name__}: {message}")
