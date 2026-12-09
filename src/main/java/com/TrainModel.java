package com.njit.cs643;

import org.apache.spark.SparkConf;
import org.apache.spark.ml.Pipeline;
import org.apache.spark.ml.PipelineModel;
import org.apache.spark.ml.PipelineStage;
import org.apache.spark.ml.evaluation.RegressionEvaluator;
import org.apache.spark.ml.feature.OneHotEncoder;
import org.apache.spark.ml.feature.StringIndexer;
import org.apache.spark.ml.feature.VectorAssembler;
import org.apache.spark.ml.regression.GBTRegressor;
import org.apache.spark.ml.regression.LinearRegression;
import org.apache.spark.ml.regression.RandomForestRegressor;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;

import java.io.IOException;
import java.util.LinkedHashMap;
import java.util.Map;

public class TrainModel {

    public static void main(String[] args) throws IOException {
        if (args.length < 3) {
            System.err.println("Usage: TrainModel <trainingCsvPath> <validationCsvPath> <modelOutputPath>");
            System.exit(1);
        }

        String trainPath = args[0];
        String valPath = args[1];
        String modelOutputPath = args[2];

        SparkConf conf = new SparkConf().setAppName("CS643-Parallel-Energy-Model-Training");
        if (!conf.contains("spark.master")) {
            conf.setMaster("local[*]");
        }

        SparkSession spark = SparkSession.builder().config(conf).getOrCreate();
        spark.sparkContext().setLogLevel("ERROR");

        System.out.println("==================================================================");
        System.out.println("CS 643 Parallel ML Training - Apache Spark Cluster");
        System.out.println("Master           : " + spark.sparkContext().master());
        System.out.println("Default Parallel : " + spark.sparkContext().defaultParallelism());
        System.out.println("Training Input   : " + trainPath);
        System.out.println("Validation Input : " + valPath);
        System.out.println("Model Output     : " + modelOutputPath);
        System.out.println("==================================================================");

        // Repartition across cluster executors so parallel tasks utilize all worker nodes
        int partitions = Math.max(8, spark.sparkContext().defaultParallelism());
        Dataset<Row> trainDf = DataUtils.loadDataset(spark, trainPath).repartition(partitions).cache();
        Dataset<Row> valDf = DataUtils.loadDataset(spark, valPath).repartition(partitions).cache();

        System.out.printf("Loaded %d training rows and %d validation rows across %d partitions.%n%n",
                trainDf.count(), valDf.count(), partitions);

        // Feature preprocessing stages: full-rank one-hot encoding + feature vector assembly
        StringIndexer buildingIndexer = new StringIndexer()
                .setInputCol("Building Type")
                .setOutputCol("BuildingTypeIdx")
                .setHandleInvalid("error");

        StringIndexer dayIndexer = new StringIndexer()
                .setInputCol("Day of Week")
                .setOutputCol("DayOfWeekIdx")
                .setHandleInvalid("error");

        OneHotEncoder oneHotEncoder = new OneHotEncoder()
                .setInputCols(new String[]{"BuildingTypeIdx", "DayOfWeekIdx"})
                .setOutputCols(new String[]{"BuildingTypeVec", "DayOfWeekVec"})
                .setDropLast(true);

        VectorAssembler assembler = new VectorAssembler()
                .setInputCols(new String[]{
                        "BuildingTypeVec",
                        "DayOfWeekVec",
                        "Square Footage",
                        "Number of Occupants",
                        "Appliances Used",
                        "Average Temperature"
                })
                .setOutputCol("features");

        // Candidate MLlib regressors & hyperparameter configurations
        Map<String, PipelineStage> candidates = new LinkedHashMap<>();

        candidates.put("OLS LinearRegression (regParam=0.0, solver=normal)",
                new LinearRegression()
                        .setFeaturesCol("features")
                        .setLabelCol(DataUtils.LABEL_COL)
                        .setRegParam(0.0)
                        .setElasticNetParam(0.0)
                        .setSolver("normal")
                        .setMaxIter(100));

        candidates.put("Ridge LinearRegression (regParam=0.01, L2)",
                new LinearRegression()
                        .setFeaturesCol("features")
                        .setLabelCol(DataUtils.LABEL_COL)
                        .setRegParam(0.01)
                        .setElasticNetParam(0.0)
                        .setMaxIter(100));

        candidates.put("ElasticNet LinearRegression (regParam=0.1, alpha=0.5)",
                new LinearRegression()
                        .setFeaturesCol("features")
                        .setLabelCol(DataUtils.LABEL_COL)
                        .setRegParam(0.1)
                        .setElasticNetParam(0.5)
                        .setMaxIter(100));

        candidates.put("RandomForestRegressor (numTrees=100, maxDepth=10)",
                new RandomForestRegressor()
                        .setFeaturesCol("features")
                        .setLabelCol(DataUtils.LABEL_COL)
                        .setNumTrees(100)
                        .setMaxDepth(10)
                        .setSeed(42L));

        candidates.put("GBTRegressor (maxIter=100, maxDepth=5)",
                new GBTRegressor()
                        .setFeaturesCol("features")
                        .setLabelCol(DataUtils.LABEL_COL)
                        .setMaxIter(100)
                        .setMaxDepth(5)
                        .setSeed(42L));

        RegressionEvaluator rmseEvaluator = new RegressionEvaluator()
                .setLabelCol(DataUtils.LABEL_COL)
                .setPredictionCol("prediction")
                .setMetricName("rmse");

        RegressionEvaluator r2Evaluator = new RegressionEvaluator()
                .setLabelCol(DataUtils.LABEL_COL)
                .setPredictionCol("prediction")
                .setMetricName("r2");

        String bestModelName = null;
        PipelineModel bestModel = null;
        double bestValRmse = Double.POSITIVE_INFINITY;

        System.out.printf("%-55s | %-14s | %-14s | %-10s%n",
                "Candidate Model", "Train RMSE", "Val RMSE", "Val R2");
        System.out.println("------------------------------------------------------------------------------------------------------");

        for (Map.Entry<String, PipelineStage> entry : candidates.entrySet()) {
            String name = entry.getKey();
            Pipeline pipeline = new Pipeline().setStages(new PipelineStage[]{
                    buildingIndexer, dayIndexer, oneHotEncoder, assembler, entry.getValue()
            });

            PipelineModel fitted = pipeline.fit(trainDf);
            Dataset<Row> trainPreds = fitted.transform(trainDf);
            Dataset<Row> valPreds = fitted.transform(valDf);

            double trainRmse = rmseEvaluator.evaluate(trainPreds);
            double valRmse = rmseEvaluator.evaluate(valPreds);
            double valR2 = r2Evaluator.evaluate(valPreds);

            System.out.printf("%-55s | %-14.6f | %-14.6f | %-10.6f%n",
                    name, trainRmse, valRmse, valR2);

            if (valRmse < bestValRmse) {
                bestValRmse = valRmse;
                bestModelName = name;
                bestModel = fitted;
            }
        }

        System.out.println("------------------------------------------------------------------------------------------------------");
        System.out.printf("Selected Best Model : %s%n", bestModelName);
        System.out.printf("Best Validation RMSE: %.6f%n", bestValRmse);

        if (bestModel != null) {
            bestModel.write().overwrite().save(modelOutputPath);
            System.out.println("Saved winning PipelineModel to: " + modelOutputPath);
        }

        trainDf.unpersist();
        valDf.unpersist();
        spark.stop();
    }
}