import numpy as np
from PIL import Image, ImageFilter
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torchvision import transforms
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix

from . import Logging as LOG
from . import NeuralNetwork as NN
from . import InteractivePCA as IPCA

class TestHandler():
    def __init__(self, DataSet, EpisodeLoader, Network):
        self.Samples     : list[str] = DataSet.Samples
        self.Classes     : list[str] = DataSet.Classes
        self.Images      : dict      = DataSet.Images

        self.LabelMap    : dict         = EpisodeLoader.LabelMap
        self.LookUpTable : dict         = EpisodeLoader.LookUpTable
        self.GroupOf     : dict         = EpisodeLoader.GroupOf # {<Sample_Class> : class of the network (depends on ClassGrouping)}
        self.Prototypes  : torch.Tensor = Network.Prototypes

    def ExtractData(self, LogFile, Controls, Mode="Testing"):
        # Generates one flat feature tensor with the shape [Total number of images, DINO feature dimension].
        # The classes are concatenated instead of stacked, so they can contain different numbers of images.
        # Row i of the tensor belongs to entry i of Names, Labels (class of the network), LabelIndices and Members (<Sample_Class> of the image).
        self.PreparedData = {"Names": [], "Labels": [], "LabelIndices": [], "Members": [], "FeatureTensor": torch.Tensor()}
        ClassTensors = []
        for Sample in self.Samples:
            for Class in self.Classes:
                Member = f"{Sample}_{Class}"
                Label  = self.GroupOf[Member]
                Images = self.Images[Sample][Class][Mode]
                ClassTensors.append(Images["DinoFeatures"])
                self.PreparedData["Names"]        += Images["Names"]
                self.PreparedData["Labels"]       += [Label] * len(Images["Names"])
                self.PreparedData["LabelIndices"] += [self.LabelMap[Label]] * len(Images["Names"])
                self.PreparedData["Members"]      += [Member] * len(Images["Names"])

        self.PreparedData["FeatureTensor"] = torch.cat(ClassTensors, dim=0)
        if Controls.WriteDetailedDebugInfo:
            LOG.DataExtraction(LogFile, self.PreparedData)

def NetworkTestMain(LogFile, Controls, ProtoNet, TestHandler):
    LogFile.W("\n******************************\n*   Testing the Proto Net    *\n******************************")
    print("\nTesting the trained network")
    NetworkTestApplication(LogFile, Controls, ProtoNet, TestHandler)
    PrincipalComponentAnalysis(Controls, TestHandler)
    OcclusionSensitivity(LogFile, Controls, ProtoNet, TestHandler)

def NetworkTestApplication(LogFile, Controls, Network, TestHandler):
    TestHandler.ExtractData(LogFile, Controls, "Testing")
    Network.Encoder.eval() # BatchNorm uses the running statistics from training instead of the statistics of the test data
    with torch.no_grad():
        TestHandler.PreparedData["Embeddings"] = Network.Encoder(TestHandler.PreparedData["FeatureTensor"])

    PrototypeStates = [SurfaceState(TestHandler.LookUpTable[Index]) for Index in range(len(TestHandler.LookUpTable))]
    Classifications, Probabilities, StateProbabilities = ClassifyEmbeddings(TestHandler.PreparedData["Embeddings"], Network.Prototypes, PrototypeStates)
    TestHandler.PreparedData["Probabilities"]      = Probabilities
    TestHandler.PreparedData["Classifications"]    = Classifications
    TestHandler.PreparedData["TrueStates"]         = [SurfaceState(Member) for Member in TestHandler.PreparedData["Members"]]
    TestHandler.PreparedData["PredictedStates"]    = [PrototypeStates[Index] for Index in Classifications]
    TestHandler.PreparedData["StateProbabilities"] = StateProbabilities
    # Rows: true class, columns: predicted class, both in label map order
    TestHandler.PreparedData["ConfusionMatrix"]    = confusion_matrix(TestHandler.PreparedData["LabelIndices"], TestHandler.PreparedData["Classifications"], labels=list(range(len(TestHandler.LookUpTable))))

    LOG.TestApplicationResults(LogFile, Controls, TestHandler)

def ClassifyEmbeddings(Embeddings, Prototypes, PrototypeStates: list[str]) -> tuple[list[int], list[float], list[float]]:
    # Closest prototype, its softmax probability (the confidence) and the surface state confidence of every embedding: the summed
    # probability of all prototypes with the predicted surface state. With one prototype per material and state this is the
    # probability of the state regardless of the material.
    AllProbabilities               = torch.softmax(-NN.EuclideanDistance(Embeddings, Prototypes), dim=1)
    Probabilities, Classifications = AllProbabilities.max(1)
    SameState = torch.tensor([[PrototypeStates[Index] == State for State in PrototypeStates] for Index in Classifications.tolist()])
    return Classifications.tolist(), Probabilities.tolist(), (AllProbabilities * SameState).sum(1).tolist()

def PlotSurfaceStateScores(Controls, TestHandler):
    # Surface state score of every test tile: distance to the nearest polished prototype minus distance to the nearest scratched one.
    # A tile is scratched from 0 on (its nearest prototype is scratched), so the plot shows how clearly the tiles are separated.
    # SurfaceStateScores.png in the run folder
    States = [SurfaceState(TestHandler.LookUpTable[Index]) for Index in range(len(TestHandler.LookUpTable))]
    if not {"Polished", "Scratched"} <= set(States):
        return
    Scratched = torch.tensor([State == "Scratched" for State in States])
    Distances = NN.EuclideanDistance(TestHandler.PreparedData["Embeddings"], TestHandler.Prototypes)
    Scores    = (Distances[:, ~Scratched].min(1).values - Distances[:, Scratched].min(1).values).numpy()
    Members   = np.array(TestHandler.PreparedData["Members"])
    LOG.PlotValueDistribution({(Sample, Class): Scores[Members == f"{Sample}_{Class}"] for Sample in TestHandler.Samples for Class in TestHandler.Classes}, 0,
                              f"{Controls.OutputPath}/SurfaceStateScores.png", LogScale=True,
                              XLabel="Surface state score: distance to the nearest polished minus to the nearest scratched prototype")

def SurfaceState(ClassName: str) -> str:
    # Class names are <Material>_<SurfaceState> or only <SurfaceState>
    return ClassName.split("_")[-1]

def PrincipalComponentAnalysis(Controls, TestHandler, NumberOfComponents: int = 2):
    # Each PCA is fitted on the test set it shows. The prototypes are projected with the PCA of the embeddings.
    Features = TestHandler.PreparedData["FeatureTensor"].numpy()
    Pca      = PCA(n_components=NumberOfComponents).fit(Features)
    FeatureView = {"Name": "DINO features", "Coordinates": Pca.transform(Features), "Variance": Pca.explained_variance_ratio_, "Prototypes": None}
    LOG.PlotPrincipalComponentAnalysis(Controls, TestHandler, FeatureView["Coordinates"], FeatureView["Variance"],
                                       "PCA_DinoFeatures", Title="Extracted Features")

    Embeddings = TestHandler.PreparedData["Embeddings"].numpy()
    Pca        = PCA(n_components=NumberOfComponents).fit(Embeddings)
    LOG.PlotPrincipalComponentAnalysis(Controls, TestHandler, Pca.transform(Embeddings), Pca.explained_variance_ratio_, "PCA_Embeddings", Pca.transform(TestHandler.Prototypes.numpy()), Title="Embeddings (Test data & Prototypes)")

def OcclusionSensitivity(LogFile, Controls, ProtoNet, TestHandler):
    ImageIndices = [TestHandler.PreparedData["Names"].index("18201_Scratched_Testing_1303893789.tif")]
    
    for Index in tqdm(ImageIndices, desc="Occlusion Maps", unit="image"):
        OcclusionData = GetOcclusionMap(LogFile, Controls, ProtoNet, TestHandler, Index=Index, Stride=16, EqualizePatchSizes=False)
        PlotOcclusionSensitivity(Controls, OcclusionData)

def GetOcclusionMap(LogFile, Controls, ProtoNet, TestHandler, Index: int = 0, Mode: str = "Testing", WindowSize: int = 64, Stride: int = 16, EqualizePatchSizes: bool = True):
    Label      = TestHandler.PreparedData["Labels"][Index]
    Sample     = Label.split("_")[0]
    Class      = Label.split("_")[1]
    Name       = TestHandler.PreparedData["Names"][Index]
    ImagePath  = f"{Controls.DataSetPath}/Images/{Sample}/{Class}/{Mode}/{Name}"
    PilImage     = Image.open(ImagePath).convert("RGB")

    # TODO: DINOv1 model is hardcoded. This needs to change, if and when other models are implemented.
    DinoModel = NN.DINOv1Model()
    AttentionMap = DinoModel.GetAttentionMap(PilImage).numpy()
    PatchSize_px = DinoModel.Model.patch_embed.patch_size # type: ignore

    if EqualizePatchSizes:
        WindowSize = PatchSize_px

    LogFile.W(f"\nOcclusion sensitivity analysis for {Sample}, {Class}, {Name} with window size {WindowSize} and stride {Stride}")
    
    BlurredImage = PilImage.filter(ImageFilter.GaussianBlur(radius=WindowSize / 4))
    BlurredArray = np.array(BlurredImage)
    ImageArray   = np.array(PilImage)
    ImageHeight, ImageWidth = ImageArray.shape[:2]

    OcclusionSlices : list[tuple[slice, slice]] = []
    OccludedImages  : list[Image.Image]         = [PilImage]

    YPositions = range(0, ImageHeight - WindowSize + 1, Stride)
    XPositions = range(0, ImageWidth  - WindowSize + 1, Stride)
    for YPosition in tqdm(YPositions, desc="Creating occlusions", unit=" rows", leave=False):
        for XPosition in XPositions:
            OcclusionSlice = (slice(YPosition, YPosition + WindowSize), slice(XPosition, XPosition + WindowSize))

            OccludedArray = ImageArray.copy()
            OccludedArray[OcclusionSlice] = BlurredArray[OcclusionSlice]
            OccludedImage = Image.fromarray(OccludedArray)

            OcclusionSlices.append(OcclusionSlice)
            OccludedImages.append(OccludedImage)

    ImageData = {"Images": OccludedImages, "Names": [Name] * len(OccludedImages)}
    DinoModel.ApplyNetwork(ImageData, LogFile, DetailedLog=Controls.WriteDetailedDebugInfo)

    WasTraining = ProtoNet.Encoder.training
    ProtoNet.Encoder.eval()
    with torch.no_grad():
        Embeddings    = ProtoNet.Encoder(ImageData["DinoFeatures"])            # [NumberOfImages, EmbeddingDim]
        Distances     = NN.EuclideanDistance(Embeddings, ProtoNet.Prototypes)  # [NumberOfImages, NumberOfClasses]
    ProtoNet.Encoder.train(WasTraining)

    ClassDistances = Distances[:, TestHandler.LabelMap[Label]]
    BaselineDistance = ClassDistances[0]
    OccludedDistances = ClassDistances[1:]

    OcclusionMap = np.zeros((ImageHeight, ImageWidth), dtype=np.float32)
    Counts  = np.zeros((ImageHeight, ImageWidth), dtype=np.float32)

    for OcclusionSlice, OccludedDistance in zip(OcclusionSlices, OccludedDistances):
        DistanceIncrease = (OccludedDistance - BaselineDistance)/BaselineDistance * 100
        OcclusionMap[OcclusionSlice] += max(0, DistanceIncrease.item())

    Counts[Counts == 0] = 1
    OcclusionMap /= Counts
    return {"Name": Name, "PilImage": PilImage, "AttentionMap": AttentionMap, "OcclusionMap": OcclusionMap, "PatchSize_px": PatchSize_px}

def PlotOcclusionSensitivity(Controls, OcclusionData):
    Figure, (AttentionFigure, OcclusionFigure) = plt.subplots(1, 2, figsize=(16, 6))

    # DINO Attention Map
    AttentionExtent = (0, OcclusionData["AttentionMap"].shape[1] * OcclusionData["PatchSize_px"], OcclusionData["AttentionMap"].shape[0] * OcclusionData["PatchSize_px"], 0)
    AttentionFigure.imshow(OcclusionData["PilImage"])
    Overlay2 = AttentionFigure.imshow( OcclusionData["AttentionMap"], cmap="jet", alpha=0.5, interpolation="nearest", extent=AttentionExtent)
    Figure.colorbar(Overlay2, ax=AttentionFigure, label="CLS Attention")
    AttentionFigure.set_title("DINO Attention")
    AttentionFigure.axis("off")

    # Occlusion Map
    OcclusionFigure.imshow(OcclusionData["PilImage"])
    Overlay1 = OcclusionFigure.imshow(OcclusionData["OcclusionMap"], cmap="hot", alpha=0.5, vmin=0, vmax=0.75 * np.abs(OcclusionData["OcclusionMap"]).max())
    Figure.colorbar(Overlay1, ax=OcclusionFigure, label="Distance increase [%]")
    OcclusionFigure.set_title("Occlusion Map")
    OcclusionFigure.axis("off")

    Figure.tight_layout()
    Figure.savefig(f"{Controls.OutputPath}/OcclusionMap_{OcclusionData["Name"].split(".")[0]}.png", dpi=200, bbox_inches="tight")
    plt.close(Figure)


    '''
    MaximumAbsoluteValue = 0.75*np.abs(OcclusionData["OcclusionMap"]).max()
    Figure, Axis = plt.subplots(figsize=(8, 6))
    Axis.imshow(OcclusionData["PilImage"])
    Overlay = Axis.imshow(OcclusionData["OcclusionMap"], cmap="hot", alpha=0.5, vmin=0, vmax=MaximumAbsoluteValue)
    Figure.colorbar(Overlay, ax=Axis, label="Distance increase [%]")
    Axis.axis("off")
    Figure.savefig(f"{Controls.OutputPath}/OcclusionMap_{OcclusionData["Name"].split(".")[0]}.png", dpi=200, bbox_inches="tight")
    plt.close(Figure)
    

    Figure, Axis = plt.subplots(figsize=(8, 6))
    GridHeight, GridWidth = OcclusionData["AttentionMap"].shape
    Axis.imshow(OcclusionData["PilImage"])
    Overlay = Axis.imshow(OcclusionData["AttentionMap"], cmap = "jet", alpha = 0.5, interpolation = "nearest", extent = (0, GridWidth * OcclusionData["PatchSize_px"], GridHeight * OcclusionData["PatchSize_px"], 0),)
    Figure.colorbar(Overlay, ax=Axis, label="CLS Attention")
    Axis.axis("off")
    Figure.savefig(f"{Controls.OutputPath}/DINOAttention_{OcclusionData["Name"]}.png", bbox_inches="tight")
    plt.close(Figure)
    '''

    '''
    RelevanceMap = ProtoNetPatchRelevance(ProtoNet, DinoModel, PilImage, 1)

    Figure, Axis = plt.subplots(figsize=(8, 6))
    GridHeight, GridWidth = RelevanceMap.shape
    Axis.imshow(PilImage)
    Overlay = Axis.imshow(RelevanceMap, cmap = "jet", alpha = 0.5, interpolation = "nearest", extent = (0, GridWidth * PatchSize_px, GridHeight * PatchSize_px, 0),)
    Figure.colorbar(Overlay, ax=Axis, label="Relevance")
    Axis.axis("off")
    Figure.savefig(f"{Controls.OutputPath}/RelevanceMap_{Name}.png", bbox_inches="tight")
    plt.close(Figure)

def ProtoNetPatchRelevance(ProtoNet, DinoModel, PilImage: Image.Image, TargetIndex: int) -> np.ndarray:
    """
    Gradient x activation map of the full pipeline (DINO + ProtoNet) for the class TargetIndex.
    Returns [GridHeight, GridWidth]. Positive values: the patch increases the log probability of the class.
    """
    WasTraining = ProtoNet.Encoder.training
    ProtoNet.Encoder.eval()  # BatchNorm must use running statistics for a single image

    CapturedTokens = {}
    def CaptureTokens(Module, Inputs):
        CapturedTokens["Tokens"] = Inputs[0]  # [1, 1 + NumberOfPatches, 768]

    Hook = DinoModel.Model.blocks[0].register_forward_pre_hook(CaptureTokens)  # type: ignore

    InputTensor = DinoModel.Preprocessor(PilImage).unsqueeze(0)
    try:
        Features = DinoModel.Model(InputTensor)  # type: ignore  --  [1, 768], with gradient tracking
    finally:
        Hook.remove()

    Embedding        = ProtoNet.Encoder(Features)
    Distances        = NN.EuclideanDistance(Embedding, ProtoNet.Prototypes)
    Score            = -Distances[0, TargetIndex]

    Tokens   = CapturedTokens["Tokens"]
    Gradient = torch.autograd.grad(Score, Tokens)[0]                   # [1, 1 + NumberOfPatches, 768]
    Relevance = (Gradient * Tokens).sum(dim=-1)[0, 1:].clamp(min=0)    # [NumberOfPatches], CLS token excluded

    ProtoNet.Encoder.train(WasTraining)

    PatchSize = DinoModel.Model.patch_embed.patch_size  # type: ignore
    PatchHeight_px, PatchWidth_px = (PatchSize, PatchSize) if isinstance(PatchSize, int) else PatchSize
    GridHeight = InputTensor.shape[-2] // PatchHeight_px
    GridWidth  = InputTensor.shape[-1] // PatchWidth_px

    return Relevance.detach().reshape(GridHeight, GridWidth).numpy()
    '''