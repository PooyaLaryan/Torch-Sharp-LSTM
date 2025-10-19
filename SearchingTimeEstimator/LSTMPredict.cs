using TorchSharp;
using static TorchSharp.torch.utils;

namespace SearchingTimeEstimator;

public interface ILSTMPredict
{
    Task<float> Estimate(List<EstimateParam> parameters);
}

public class LSTMPredict : ILSTMPredict
{
    private readonly List<string> h3_ids = new List<string>
    {
        "874360854ffffff", "874360850ffffff",
        "874360872ffffff", "874360856ffffff", "874360870ffffff"
    };

    private torch.nn.Module? model;
    private bool modelLoaded = false;

    public async Task<float> Estimate(List<EstimateParam> parameters)
    {
        if (!modelLoaded)
            await LoadModel();

        var values = InitData(parameters);
        using var tensorInput = torch.tensor(values).to(torch.float32);
        var input = tensorInput.unsqueeze(0);

        torch.nn.Module lstmModel = model!;
        dynamic dynLstmModel = lstmModel;
        using var y_pred = dynLstmModel.forward(input);

        var predArray = y_pred.data<float>().ToArray() as float[];

        return predArray[0];
    }

    private async Task LoadModel()
    {
        var path = Path.Combine(Directory.GetCurrentDirectory(), "best_lstm_model_large.pt");

        if (!System.IO.File.Exists(path))
            throw new FileNotFoundException("Model file not found", path);

        model = torch.jit.load(path);
        model.eval();
        modelLoaded = true;
        await Task.CompletedTask;
    }

    private double[,] InitData(List<EstimateParam> estimateParams)
    {
        double[,] data = new double[3, 9];
        ConvertTimeToSinCos(ref data, estimateParams, 0, 1);
        ConvertTimeToSinCos(ref data, estimateParams, 2, 3);
        H3Convert(ref data, estimateParams.First().H3);
        return data;
    }

    private void ConvertTimeToSinCos(ref double[,] data, List<EstimateParam> estimateParams, int start, int end)
    {
        for (int i = 0; i <= estimateParams.Count - 1; i++)
        {
            data[i, start] = Math.Sin(2 * Math.PI * estimateParams[i].StartTime / 1440);
            data[i, end] = Math.Sin(2 * Math.PI * estimateParams[i].StartTime / 1440);
        }
    }

    private void H3Convert(ref double[,] data, string h3)
    {
        var index = h3_ids.FindIndex(x => x == h3);

        if(index == -1)
        {
            index = 0;
        }
        
        for (int i = 0; i < 3; i++)
        {
            data[i, 4 + index] = 1;
        }
    }
}
