using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace SearchingTimeEstimator
{
    public class LSTMModel : torch.nn.Module
    {
        private readonly LSTM lstm;
        private readonly Linear fc;

        public LSTMModel(int inputSize, int hiddenSize, int numLayers, int numClasses)
            : base(nameof(LSTMModel))
        {
            lstm = torch.nn.LSTM(inputSize, hiddenSize, numLayers, batchFirst: true);
            fc = torch.nn.Linear(hiddenSize, numClasses);
            RegisterComponents();
        }

        public Tensor forward(Tensor x)
        {
            var (output, _, _) = lstm.forward(x);

            var result = fc.forward(output);
            return result;
        }
    }
}
