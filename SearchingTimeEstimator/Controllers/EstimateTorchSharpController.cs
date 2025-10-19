using Microsoft.AspNetCore.Mvc;

namespace SearchingTimeEstimator.Controllers
{
    [ApiController]
    [Route("predict")]
    public class EstimateTorchSharpController : ControllerBase
    {
        private readonly ILSTMPredict lSTMPredict;

        public EstimateTorchSharpController(ILSTMPredict lSTMPredict)
        {
            this.lSTMPredict = lSTMPredict;
        }

        [HttpPost("Estimate")]
        public async Task<IActionResult> Estimate(List<EstimateParam> estimateParams)
        {
            var result = await lSTMPredict.Estimate(estimateParams);
            return Ok(result);
        }
    }
}
