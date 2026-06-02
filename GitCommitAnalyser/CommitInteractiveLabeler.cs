using Microsoft.ML;
using GitCommitAnalyser.Core;

namespace GitCommitAnalyser
{
    public class CommitInteractiveLabeler
    {
        private readonly MLContext _mlContext;
        private readonly CommitLabeler _predictor;

        public CommitInteractiveLabeler(MLContext mlContext, ITransformer model, Dictionary<uint, string> clusterNames)
        {
            _mlContext = mlContext;
            _predictor = new CommitLabeler(mlContext, model, clusterNames);
        }

        public void StartInteractiveLoop()
        {
            Console.WriteLine("\n========================================");
            Console.WriteLine("--- Interactive Commit Formatting ---");
            Console.WriteLine("Enter a raw commit message to see it mapped to its AI cluster label.");
            Console.WriteLine("Type 'exit' to quit.");
            Console.WriteLine("========================================\n");

            while (true)
            {
                Console.Write("Enter commit message: ");
                var input = Console.ReadLine();

                if (string.IsNullOrWhiteSpace(input)) continue;
                if (input.Equals("exit", StringComparison.OrdinalIgnoreCase)) 
                {
                    Console.WriteLine("Exiting interactive mode.");
                    break;
                }

                var formattedCommit = _predictor.FormatCommitMessage(input);
                Console.WriteLine($"Formatted => {formattedCommit}\n");
            }
        }
    }
}
