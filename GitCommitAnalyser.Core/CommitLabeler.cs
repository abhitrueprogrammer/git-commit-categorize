using Microsoft.ML;

namespace GitCommitAnalyser.Core
{
    public class CommitLabeler
    {
        private readonly PredictionEngine<CommitMLData, CommitPredictionWithData> _predictionEngine;
        private readonly Dictionary<uint, string> _clusterNames;

        public CommitLabeler(MLContext mlContext, ITransformer model, Dictionary<uint, string> clusterNames = null)
        {
            _predictionEngine = mlContext.Model.CreatePredictionEngine<CommitMLData, CommitPredictionWithData>(model);
            _clusterNames = clusterNames;
        }

        public uint PredictClusterId(CommitMLData inputData)
        {
            var prediction = _predictionEngine.Predict(inputData);
            return prediction.PredictedClusterId;
        }

        public string FormatCommitMessage(string commitName)
        {
            var inputData = new CommitMLData 
            { 
                CommitName = commitName, 
                CommitDescription = string.Empty, 
                Repository = "InteractiveInput" 
            };

            var predictedClusterId = PredictClusterId(inputData);

            string label = _clusterNames != null && _clusterNames.TryGetValue(predictedClusterId, out var name) 
                ? name 
                : $"Cluster_{predictedClusterId}";

            return $"{label}: {commitName}";
        }
    }
}