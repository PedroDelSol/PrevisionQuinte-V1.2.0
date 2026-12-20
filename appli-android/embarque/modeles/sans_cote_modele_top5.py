### Types to hold CTR's data

class catboost_model_ctr(object):
    def __init__(self, base_hash, base_ctr_type, target_border_idx, prior_num, prior_denom, shift, scale):
        self.base_hash = base_hash
        self.base_ctr_type = base_ctr_type
        self.target_border_idx = target_border_idx
        self.prior_num = prior_num
        self.prior_denom = prior_denom
        self.shift = shift
        self.scale = scale

    def calc(self, count_in_class, total_count):
        ctr = (count_in_class + self.prior_num) / float(total_count + self.prior_denom)
        return (ctr + self.shift) * self.scale


class catboost_bin_feature_index_value(object):
    def __init__(self, bin_index, check_value_equal, value):
        self.bin_index = bin_index
        self.check_value_equal = check_value_equal
        self.value = value


class catboost_ctr_mean_history(object):
    def __init__(self, sum, count):
        self.sum = sum
        self.count = count


class catboost_ctr_value_table(object):
    def __init__(self, index_hash_viewer, target_classes_count, counter_denominator, ctr_mean_history, ctr_total):
        self.index_hash_viewer = index_hash_viewer
        self.target_classes_count = target_classes_count
        self.counter_denominator = counter_denominator
        self.ctr_mean_history = ctr_mean_history
        self.ctr_total = ctr_total

    def resolve_hash_index(self, hash):
        try:
            return self.index_hash_viewer[hash]
        except KeyError:
            return None


class catboost_ctr_data(object):
    def __init__(self, learn_ctrs):
        self.learn_ctrs = learn_ctrs


class catboost_projection(object):
    def __init__(self, transposed_cat_feature_indexes, binarized_indexes):
        self.transposed_cat_feature_indexes = transposed_cat_feature_indexes
        self.binarized_indexes = binarized_indexes


class catboost_compressed_model_ctr(object):
    def __init__(self, projection, model_ctrs):
        self.projection = projection
        self.model_ctrs = model_ctrs


class catboost_model_ctrs_container(object):
    def __init__(self, used_model_ctrs_count, compressed_model_ctrs, ctr_data):
        self.used_model_ctrs_count = used_model_ctrs_count
        self.compressed_model_ctrs = compressed_model_ctrs
        self.ctr_data = ctr_data


###  Model data
class catboost_model(object):
    float_features_index = [
        1, 3, 4, 5, 7, 8, 10, 11, 13, 14, 18, 20, 23, 25, 27, 29, 30, 31, 32, 35, 36, 39, 44, 45, 47, 49, 50, 51, 53, 54, 57, 62, 65, 71, 72, 74, 79, 80,
    ]
    float_feature_count = 81
    cat_feature_count = 13
    binary_feature_count = 60
    tree_count = 14
    float_feature_borders = [
        [47500, 93000],
        [8.5, 9.5],
        [8.5],
        [5.5],
        [17.5],
        [1.5],
        [1.5],
        [0.166666672],
        [-3.40282347e+38],
        [22.75],
        [24.5499992],
        [-3.40282347e+38],
        [33.25],
        [74.5],
        [1858],
        [0.319805205],
        [1891.00293, 4323.16357],
        [3.62882996, 5.17500019, 7.60999966, 8.88999939, 9.01499939],
        [4.20802164, 5.04157639],
        [0.140000001],
        [0.303571433],
        [50700],
        [0.542940378],
        [0.0544392541],
        [0.0579831935],
        [-6622.45215],
        [-1.07179499, 0.193749994],
        [0.25, 0.75],
        [0.25],
        [0.5],
        [1.5],
        [0.0916666687],
        [1.00836742],
        [0.269696981, 0.289915979, 0.50999999],
        [12.5, 15.5, 19.5],
        [1.5],
        [0.5],
        [-0.25],
    ]
    tree_depth = [6, 1, 3, 6, 6, 6, 6, 6, 6, 6, 4, 6, 6, 6]
    tree_split_border = [1, 1, 1, 1, 1, 2, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 2, 2, 1, 1, 1, 2, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 4, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 2, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 5, 1, 1, 1, 1]
    tree_split_feature_index = [48, 29, 59, 33, 50, 18, 37, 34, 8, 31, 2, 45, 14, 19, 13, 46, 16, 17, 27, 11, 54, 43, 0, 1, 55, 52, 30, 33, 17, 34, 15, 36, 44, 53, 25, 7, 20, 12, 10, 38, 33, 17, 6, 51, 42, 3, 28, 1, 26, 23, 21, 24, 27, 16, 4, 35, 17, 58, 22, 32, 34, 47, 39, 40, 5, 41, 0, 49, 9, 17, 18, 26, 56, 57]
    tree_split_xor_mask = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    cat_features_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    one_hot_cat_feature_index = []
    one_hot_hash_values = [
    ]
    ctr_feature_borders = [
        [4.99999905],
        [6.99999905],
        [4.99999905],
        [4.99999905],
        [1.99999905],
        [4.99999905],
        [13.999999],
        [7.99999905],
        [4.99999905],
        [3.99999905],
        [0.999998987],
        [1.99999905],
        [11.999999],
        [3.99999905],
        [6.99999905],
        [3.99999905],
        [2.99999905],
        [1.99999905],
        [7.99999905],
        [3.99999905],
        [9.99999905],
        [0.999998987]
    ]
    ## Aggregated array of leaf values for trees. Each tree is represented by a separate line:
    leaf_values = [
        [0], [-0.1014888531146887], [0], [-0.06852322005308228], [-0.01566998777911763], [-0.03186504841248318], [-0.04507496858430363], [-0.0315233301558733], [0], [-0.09485049250014048], [0], [0.06852322005308228], [-0.09485049250014048], [-0.01919672302303628], [-0.04507496858430363], [-0.001951605828675534], [0], [0], [0], [0], [0], [-0.04507496858430363], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [-0.1219335945045408], [0], [-0.04507496858430363], [0], [-0.03291299941901749], [0], [-0.03907928670998376], [0], [-0.06852322005308228], [0], [0.04507496858430364], [-0.02423705837895816], [-0.03126802241686079], [0], [-0.02233762783075914], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [-0.04507496858430363],
        [-0.02878416401745173], [-0.01373811642255745],
        [-0.02864437429449214], [-0.01132994617797461], [-0.02291677975771528], [0.01485435099549923], [-0.02950582763777302], [0.001698109336970177], [-0.01808336287285334], [0.06918994517024074],
        [-0.03399838275482593], [-0.05292775259575331], [0], [0], [-0.006751163667691175], [-0.03232967680122955], [0.04689281526022987], [0], [-0.03688446011486336], [-0.04327875679989758], [0], [0], [0], [0.02723048720199036], [0], [0], [0], [0], [0], [0], [-0.03707782672945236], [0.04585839419247119], [0], [0], [0], [0], [0], [0], [-0.06341101847265916], [0], [0], [0], [-0.1275160679669289], [-0.1186170806581188], [0], [0.04636244402058372], [-0.01555164023243512], [-0.0341525360928921], [-0.1135049116062947], [-0.02410072539062017], [-0.07608479890036099], [-0.1073728422841669], [0], [-0.04353219248957776], [-0.008974039908810417], [-0.04371629144223469], [0], [0], [0.003026182940937565], [0], [0], [0], [-0.05516738239932493], [-0.08498956005418848], [0], [0], [-0.05648883677478694], [0.002797625135304901], [0], [0], [-0.0555203306970426], [-0.08045124061792785], [0], [0],
        [0], [0.04755590240029649], [0.04721146959181403], [-0.02790395074033868], [0], [0], [0], [0], [0], [0], [0], [-0.08024713251160873], [0], [0], [0], [0], [0], [-0.01173290575463013], [-0.04356753033215124], [-0.02175626547971681], [0], [-0.02120169043776442], [-0.06540344157534365], [0.01482644462007784], [0.003360389125856632], [-0.007625393733702514], [-0.02606779619704845], [-0.02185598021832076], [0], [0.0841500771700377], [0], [0.002156925359316459], [0], [-0.04103010664521091], [0], [-0.09126458573637806], [0], [0], [0], [0], [0], [-0.06521951399225147], [0], [0.00331129222771396], [0], [0], [0], [0], [0], [-0.02520634863507308], [-0.04360823596752436], [-0.03690276291636509], [0], [0.02641802164795388], [0], [0.002987999543649265], [0], [-0.04271380565778544], [-0.01802451959903908], [-0.0277348093834174], [0], [0], [0], [-0.04330098961347673],
        [-0.009849554137645428], [-0.04456422649051818], [-0.02140381899464473], [0], [-0.02282078845264107], [-0.01556412650893938], [-0.03807035976195739], [-0.02774681648079864], [0], [0], [0], [0], [-0.05853343465601985], [-0.03497687649258326], [-0.01524836243880587], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0.005828144308477136], [-0.07847566021322668], [0], [-0.00903374527748046], [-0.04682738410225478], [-0.02456053948959359], [-0.004851175060478682], [0], [0.04785123885419013], [0], [0], [-0.004125696827159481], [-0.04216083442245242], [-0.06170745974144137], [-0.06402258497445544], [0], [0], [0], [0], [-0.04287848600690267], [0], [0.003738275583892276], [0], [0], [0], [0], [0], [0], [0], [0], [0],
        [0.005117976935463424], [-0.0413282762219804], [0], [0], [-0.02680397338891], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0.02902656924238724], [-0.04004912868134947], [0.03331444800139354], [-0.07950488521093416], [-0.02034795746503293], [-0.03896272134258321], [-0.006192472936597157], [-0.0215707231051725], [0], [0], [0], [0], [0], [0], [0], [0], [-0.02070872621541737], [-0.04304842140303422], [-0.01037675890236351], [0.08810519872345098], [-0.01933914609320617], [-0.05948303348811023], [-0.0003475753645068115], [-0.02913324438665868], [0], [-0.04198934381315527], [0], [0], [0.00414138130417123], [-0.05398365660436094], [-0.07968081478838247], [-0.04213336347865348], [-0.01895661450379055], [-0.03201441226909833], [0.04751724362459891], [0.04502668344079979], [-0.02821436379907105], [-0.03341065419544755], [-0.0004744690372230851], [-0.00571623897324414], [0], [0], [0], [0], [0], [0], [0], [0],
        [-0.01809769262283433], [-0.01839450247865594], [0], [0], [-0.04166286233221615], [0.1099671809591728], [-0.04333714751330861], [-0.02214382828326649], [0.0009426910534205163], [-0.02786405219521709], [0], [0], [0.02174682184117644], [-0.01329702467595893], [0.004879449048903313], [0.008369603845793673], [-0.02381762563251034], [0.002782506576160387], [0], [0], [0], [0.00777012820825051], [-0.009548391105593171], [0.09762952648065555], [-0.03666635795705383], [-0.012480697029937], [0], [0], [-0.07226311067283145], [0.006644983482196437], [0.003463341916223473], [0.04342810775680294], [-0.05698096639224608], [-0.01285670559922385], [0], [0], [-0.07757615897442666], [-0.04168248599821985], [-0.01961514757592254], [-0.01990431221083936], [-0.05028537218491998], [-0.02557567261097046], [0], [0], [-0.008828420561268049], [-0.02786432053010552], [-0.01099307437643253], [0.01380862372295041], [-0.06898770980207704], [-0.01787426489023197], [0], [0], [0.006989393400097211], [-0.05274874471282026], [-0.01878177530877279], [-0.01571645640450404], [-0.02733651823735917], [-0.02593418071230458], [0], [0], [-0.001116660164160887], [-0.02044826771754763], [-0.02274252172853618], [-0.02277484586608617],
        [0.04781662260137474], [0], [0], [0], [0], [0], [0], [0], [-0.01928959194140168], [-0.02946232910281252], [-0.04065978824821698], [0], [-0.0779412175046071], [0], [-0.04161695812940428], [0], [-0.02020924217447917], [0], [-0.001822802247184263], [0], [-0.06407211861473115], [0], [0], [0], [-0.02141282402878374], [-0.02356845093676224], [-0.04684880433125052], [-0.0947194875112151], [-0.008478404279847031], [0.02376661203386976], [-0.02661009904229223], [-0.04301759308610222], [-0.04115466010383387], [0], [0], [0], [0], [0], [0], [0], [-0.004749752273477811], [-0.004277776918211958], [0], [0], [0], [0], [0], [0], [-0.03598056714539992], [0.01819225628619605], [-0.03727658053825051], [-0.0416099395759315], [0.04481995189165491], [0], [-0.07669852490621047], [0], [-0.01084498048490098], [-0.00970368664335787], [-0.04895763865420082], [-0.02507217362521526], [-0.03028714143451317], [-0.009149630197184882], [-0.01956125285402328], [-0.06280517534069194],
        [-0.01277194665689423], [0], [-0.02578513636982068], [0], [-0.02573348427774422], [0], [-0.0218235031983078], [0], [-0.01211542512902905], [0], [-0.02368662116954742], [0], [-0.01893428100926102], [0], [-0.08188209749300837], [0], [0.04899961458204429], [0.002248718274289646], [0.01620967587784737], [-0.06357872234226655], [-0.0612627874673386], [0.04686165106258514], [-0.01829367403265616], [-0.07862859162538194], [0.01301501336544914], [-0.008265022124533391], [-0.00350105038122681], [0], [0.07273552036544757], [0], [-0.06086781139699447], [-0.04026836214109208], [-0.01603999489472297], [0], [-0.06140804939083225], [0], [0], [0], [0.05070974051719316], [0], [0.04639167678236177], [0], [0], [0], [0], [0], [0.006761765490218444], [0], [-0.003049091883750436], [0.08669396890030431], [-0.01723826105074624], [0.04412726974485897], [-0.09119459099744992], [0.07077718899490273], [-0.04339149754365968], [0.02681230744990843], [0.0003456114246775688], [-0.02153141378491819], [-0.04005027960397972], [-0.01942539404069688], [0.04349182221020823], [0.00351789405826142], [-0.1084705144765171], [0],
        [-0.02756173686712791], [-0.06081725861509159], [-0.009484112138492234], [0.04681290094116605], [-0.04444074957915296], [-0.01959920875017005], [-0.001747634120100497], [0.06781181944714357], [-0.03488850348677763], [-0.0625139923372267], [-0.001094039663595273], [0.00331367058332664], [-0.01994072541941505], [0.005145856117301877], [-0.0008159792604028649], [0.01485347854390846],
        [-0.005165492378883199], [-0.03090932447043347], [0.009861025626855769], [0], [-0.02685876875868121], [-0.02459702450404613], [0], [0], [-0.04114900651664904], [0], [0], [0], [0], [0], [0], [0], [0.07369291159456548], [-0.005473041257790832], [0], [0.007865385025245808], [0.02976641782445427], [-0.0002812953144411808], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [-0.009780523341922337], [-0.02464560741412122], [-0.01865715951696874], [0.04996302824910181], [-0.01247573944591408], [-0.03565569098389415], [0.04889641826121613], [0], [0.006927332131953014], [0], [0.04675310836342961], [0], [0], [0], [0], [0], [0.03971103285762104], [-0.006723623673898853], [0], [0], [-0.01165639829043703], [-0.04114745428675366], [0], [0], [-0.03798519957947478], [0], [0], [0], [0], [0], [0], [0],
        [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [-0.02895883438050453], [-0.03772819356667487], [0], [0], [-0.03931485322916758], [0], [0], [0], [0], [0], [0.01161551800166238], [0.01208193544909938], [0], [0], [0], [0], [-0.003789156502802265], [-0.05656840987278028], [0.0009461426320651259], [-0.0583598218993587], [0], [0], [0], [0], [-0.03584623573579159], [0], [-0.03303196433182318], [-0.01482081257906378], [0.006579583701501033], [0], [0], [0], [-0.005115557699317668], [-0.02506681933291082], [0.002948807574234206], [-0.06083104645322797], [-0.01631741802283295], [0.05110862242020742], [0.008852619619650981], [0], [-0.0184820419996135], [-0.0158459707904245], [-0.02965649255901021], [-0.04125238529397093], [-0.02747009423183061], [0], [-0.002514869631599853], [-0.0135082524966981],
        [0.03591811374027646], [0], [0], [0], [-0.03568179852467773], [0], [-0.06365361956973803], [0.009551031979643602], [-0.01213289386369544], [-0.01352825929702592], [-0.06124504643111995], [-0.05761250870582599], [0.0003030811724104764], [-0.09399315800604088], [-0.052288915838526], [-0.02818448629514548], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [-0.01059616792834017], [0.007612418164444246], [0.09297645673791317], [-0.03809782000685073], [0.009894111856351044], [-0.008568069359794111], [0.01550948850436979], [0.009849589092032424], [-0.01104257201046623], [-0.03123640813969683], [-0.05229312967560944], [-0.00740350046832599], [-0.008593803719157843], [-0.0571239855228301], [-0.02139266832712175], [-0.03495167413414938], [0], [0], [0], [0], [0], [0], [0], [0], [-0.01296273584871823], [-0.03598394603168722], [0], [0], [-0.02670650081346132], [0], [-0.01301598749107684], [0]
    ]
    scale = 1
    biases = [0]
    dimension = 1
    model_ctrs = catboost_model_ctrs_container(
        used_model_ctrs_count = 22,
        compressed_model_ctrs = [
            catboost_compressed_model_ctr(
                projection = catboost_projection(
                    transposed_cat_feature_indexes = [2],
                    binarized_indexes = []
                ),
                model_ctrs = [
                    catboost_model_ctr(base_hash = 2967152236118276031, base_ctr_type = "Borders", target_border_idx = 0, prior_num = 0.5, prior_denom = 1, shift = 0, scale = 15),
                    catboost_model_ctr(base_hash = 2967152236118276031, base_ctr_type = "Borders", target_border_idx = 0, prior_num = 1, prior_denom = 1, shift = 0, scale = 15)
                ]
            ),
            catboost_compressed_model_ctr(
                projection = catboost_projection(
                    transposed_cat_feature_indexes = [2, 8],
                    binarized_indexes = []
                ),
                model_ctrs = [
                    catboost_model_ctr(base_hash = 15479591837421400311, base_ctr_type = "Borders", target_border_idx = 0, prior_num = 0.5, prior_denom = 1, shift = 0, scale = 15)
                ]
            ),
            catboost_compressed_model_ctr(
                projection = catboost_projection(
                    transposed_cat_feature_indexes = [2, 8, 9],
                    binarized_indexes = []
                ),
                model_ctrs = [
                    catboost_model_ctr(base_hash = 15479591837583285582, base_ctr_type = "Borders", target_border_idx = 0, prior_num = 0.5, prior_denom = 1, shift = 0, scale = 15)
                ]
            ),
            catboost_compressed_model_ctr(
                projection = catboost_projection(
                    transposed_cat_feature_indexes = [3],
                    binarized_indexes = []
                ),
                model_ctrs = [
                    catboost_model_ctr(base_hash = 4017420253906208356, base_ctr_type = "Counter", target_border_idx = 0, prior_num = 0, prior_denom = 1, shift = 0, scale = 15)
                ]
            ),
            catboost_compressed_model_ctr(
                projection = catboost_projection(
                    transposed_cat_feature_indexes = [5],
                    binarized_indexes = []
                ),
                model_ctrs = [
                    catboost_model_ctr(base_hash = 2967152236118276024, base_ctr_type = "Borders", target_border_idx = 0, prior_num = 0, prior_denom = 1, shift = 0, scale = 15),
                    catboost_model_ctr(base_hash = 4017420253906208354, base_ctr_type = "Counter", target_border_idx = 0, prior_num = 0, prior_denom = 1, shift = 0, scale = 15)
                ]
            ),
            catboost_compressed_model_ctr(
                projection = catboost_projection(
                    transposed_cat_feature_indexes = [5],
                    binarized_indexes = [
                        catboost_bin_feature_index_value(bin_index = 2, check_value_equal = 0, value = 1)
                    ]
                ),
                model_ctrs = [
                    catboost_model_ctr(base_hash = 13483510505149687964, base_ctr_type = "Borders", target_border_idx = 0, prior_num = 0.5, prior_denom = 1, shift = 0, scale = 15)
                ]
            ),
            catboost_compressed_model_ctr(
                projection = catboost_projection(
                    transposed_cat_feature_indexes = [6],
                    binarized_indexes = [
                        catboost_bin_feature_index_value(bin_index = 2, check_value_equal = 0, value = 1),
                        catboost_bin_feature_index_value(bin_index = 14, check_value_equal = 0, value = 1),
                        catboost_bin_feature_index_value(bin_index = 19, check_value_equal = 0, value = 1),
                        catboost_bin_feature_index_value(bin_index = 13, check_value_equal = 0, value = 1)
                    ]
                ),
                model_ctrs = [
                    catboost_model_ctr(base_hash = 13402086886675490614, base_ctr_type = "Borders", target_border_idx = 0, prior_num = 1, prior_denom = 1, shift = 0, scale = 15)
                ]
            ),
            catboost_compressed_model_ctr(
                projection = catboost_projection(
                    transposed_cat_feature_indexes = [6, 11],
                    binarized_indexes = [
                        catboost_bin_feature_index_value(bin_index = 17, check_value_equal = 0, value = 2)
                    ]
                ),
                model_ctrs = [
                    catboost_model_ctr(base_hash = 8098218997410646123, base_ctr_type = "Borders", target_border_idx = 0, prior_num = 0, prior_denom = 1, shift = 0, scale = 15)
                ]
            ),
            catboost_compressed_model_ctr(
                projection = catboost_projection(
                    transposed_cat_feature_indexes = [7],
                    binarized_indexes = []
                ),
                model_ctrs = [
                    catboost_model_ctr(base_hash = 2967152236118276026, base_ctr_type = "Borders", target_border_idx = 0, prior_num = 0, prior_denom = 1, shift = 0, scale = 15),
                    catboost_model_ctr(base_hash = 2967152236118276026, base_ctr_type = "Borders", target_border_idx = 0, prior_num = 0.5, prior_denom = 1, shift = 0, scale = 15)
                ]
            ),
            catboost_compressed_model_ctr(
                projection = catboost_projection(
                    transposed_cat_feature_indexes = [7, 12],
                    binarized_indexes = [
                        catboost_bin_feature_index_value(bin_index = 29, check_value_equal = 0, value = 1)
                    ]
                ),
                model_ctrs = [
                    catboost_model_ctr(base_hash = 7558888334807778083, base_ctr_type = "Borders", target_border_idx = 0, prior_num = 0.5, prior_denom = 1, shift = 0, scale = 15)
                ]
            ),
            catboost_compressed_model_ctr(
                projection = catboost_projection(
                    transposed_cat_feature_indexes = [8],
                    binarized_indexes = []
                ),
                model_ctrs = [
                    catboost_model_ctr(base_hash = 2967152236118276005, base_ctr_type = "Borders", target_border_idx = 0, prior_num = 0, prior_denom = 1, shift = 0, scale = 15)
                ]
            ),
            catboost_compressed_model_ctr(
                projection = catboost_projection(
                    transposed_cat_feature_indexes = [9],
                    binarized_indexes = []
                ),
                model_ctrs = [
                    catboost_model_ctr(base_hash = 2967152236118276004, base_ctr_type = "Borders", target_border_idx = 0, prior_num = 0.5, prior_denom = 1, shift = 0, scale = 15),
                    catboost_model_ctr(base_hash = 4017420253906208382, base_ctr_type = "Counter", target_border_idx = 0, prior_num = 0, prior_denom = 1, shift = 0, scale = 15)
                ]
            ),
            catboost_compressed_model_ctr(
                projection = catboost_projection(
                    transposed_cat_feature_indexes = [10],
                    binarized_indexes = []
                ),
                model_ctrs = [
                    catboost_model_ctr(base_hash = 2967152236118276007, base_ctr_type = "Borders", target_border_idx = 0, prior_num = 0.5, prior_denom = 1, shift = 0, scale = 15)
                ]
            ),
            catboost_compressed_model_ctr(
                projection = catboost_projection(
                    transposed_cat_feature_indexes = [10],
                    binarized_indexes = [
                        catboost_bin_feature_index_value(bin_index = 0, check_value_equal = 0, value = 2),
                        catboost_bin_feature_index_value(bin_index = 1, check_value_equal = 0, value = 2)
                    ]
                ),
                model_ctrs = [
                    catboost_model_ctr(base_hash = 10830621457829345063, base_ctr_type = "Borders", target_border_idx = 0, prior_num = 0.5, prior_denom = 1, shift = 0, scale = 15)
                ]
            ),
            catboost_compressed_model_ctr(
                projection = catboost_projection(
                    transposed_cat_feature_indexes = [11],
                    binarized_indexes = [
                        catboost_bin_feature_index_value(bin_index = 9, check_value_equal = 0, value = 1),
                        catboost_bin_feature_index_value(bin_index = 17, check_value_equal = 0, value = 5),
                        catboost_bin_feature_index_value(bin_index = 18, check_value_equal = 0, value = 1),
                        catboost_bin_feature_index_value(bin_index = 26, check_value_equal = 0, value = 1)
                    ]
                ),
                model_ctrs = [
                    catboost_model_ctr(base_hash = 10893056215292204021, base_ctr_type = "Borders", target_border_idx = 0, prior_num = 0, prior_denom = 1, shift = 0, scale = 15),
                    catboost_model_ctr(base_hash = 10893056215292204021, base_ctr_type = "Borders", target_border_idx = 0, prior_num = 0.5, prior_denom = 1, shift = 0, scale = 15)
                ]
            ),
            catboost_compressed_model_ctr(
                projection = catboost_projection(
                    transposed_cat_feature_indexes = [11],
                    binarized_indexes = [
                        catboost_bin_feature_index_value(bin_index = 17, check_value_equal = 0, value = 2)
                    ]
                ),
                model_ctrs = [
                    catboost_model_ctr(base_hash = 10348525076531600913, base_ctr_type = "Borders", target_border_idx = 0, prior_num = 0.5, prior_denom = 1, shift = 0, scale = 15)
                ]
            ),
            catboost_compressed_model_ctr(
                projection = catboost_projection(
                    transposed_cat_feature_indexes = [12],
                    binarized_indexes = [
                        catboost_bin_feature_index_value(bin_index = 29, check_value_equal = 0, value = 1)
                    ]
                ),
                model_ctrs = [
                    catboost_model_ctr(base_hash = 9940746511847071822, base_ctr_type = "Counter", target_border_idx = 0, prior_num = 0, prior_denom = 1, shift = 0, scale = 15)
                ]
            )
        ],
        ctr_data = catboost_ctr_data(
            learn_ctrs = {
                2967152236118276004 :
                catboost_ctr_value_table(
                    index_hash_viewer = {18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 6358669733266513619 : 4, 18446744073709551615 : 0, 18446744073709551615 : 0, 13930870666951278438 : 7, 12934556018471749143 : 3, 17915441895280059030 : 2, 15100093461579456313 : 0, 7057971120966422744 : 1, 6539882680990236120 : 5, 14635065122362832332 : 6, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0},
                    target_classes_count = 2,
                    counter_denominator = 0,
                    ctr_mean_history = [catboost_ctr_mean_history(sum = 2.38221e-43, count = 80), catboost_ctr_mean_history(sum = 8.96831e-44, count = 35), catboost_ctr_mean_history(sum = 2.8026e-44, count = 10), catboost_ctr_mean_history(sum = 6.3619e-43, count = 220), catboost_ctr_mean_history(sum = 4.62428e-44, count = 15), catboost_ctr_mean_history(sum = 9.66896e-44, count = 35), catboost_ctr_mean_history(sum = 6.72623e-44, count = 25), catboost_ctr_mean_history(sum = 2.52234e-44, count = 10)],
                    ctr_total = [170, 80, 64, 35, 20, 10, 454, 220, 33, 15, 69, 35, 48, 25, 18, 10]
                ),
                2967152236118276005 :
                catboost_ctr_value_table(
                    index_hash_viewer = {18446744073709551615 : 0, 6475856008159832001 : 1, 13298249161030499122 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 1441953278281884533 : 2, 18446744073709551615 : 0, 18446744073709551615 : 0},
                    target_classes_count = 2,
                    counter_denominator = 0,
                    ctr_mean_history = [catboost_ctr_mean_history(sum = 5.63322e-43, count = 200), catboost_ctr_mean_history(sum = 6.48801e-43, count = 225), catboost_ctr_mean_history(sum = 1.54143e-44, count = 5)],
                    ctr_total = [402, 200, 463, 225, 11, 5]
                ),
                2967152236118276007 :
                catboost_ctr_value_table(
                    index_hash_viewer = {2932337646099823112 : 0, 18073209936625507841 : 1, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 3946259307624787318 : 2, 18446744073709551615 : 0},
                    target_classes_count = 2,
                    counter_denominator = 0,
                    ctr_mean_history = [catboost_ctr_mean_history(sum = 1.08881e-42, count = 394), catboost_ctr_mean_history(sum = 9.10844e-44, count = 22), catboost_ctr_mean_history(sum = 4.76441e-44, count = 14)],
                    ctr_total = [777, 394, 65, 22, 34, 14]
                ),
                2967152236118276024 :
                catboost_ctr_value_table(
                    index_hash_viewer = {11408518418460065552 : 2, 13145227228462528816 : 3, 13298249161030499122 : 0, 2190034355498382226 : 7, 16611854326249009919 : 5, 10327712190305553189 : 4, 10558605132285338166 : 6, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 6831873253736528415 : 1},
                    target_classes_count = 2,
                    counter_denominator = 0,
                    ctr_mean_history = [catboost_ctr_mean_history(sum = 5.63322e-43, count = 200), catboost_ctr_mean_history(sum = 1.7236e-43, count = 60), catboost_ctr_mean_history(sum = 2.56438e-43, count = 90), catboost_ctr_mean_history(sum = 9.24857e-44, count = 30), catboost_ctr_mean_history(sum = 1.4013e-44, count = 5), catboost_ctr_mean_history(sum = 1.00893e-43, count = 35), catboost_ctr_mean_history(sum = 1.54143e-44, count = 5), catboost_ctr_mean_history(sum = 1.26117e-44, count = 5)],
                    ctr_total = [402, 200, 123, 60, 183, 90, 66, 30, 10, 5, 72, 35, 11, 5, 9, 5]
                ),
                2967152236118276026 :
                catboost_ctr_value_table(
                    index_hash_viewer = {18446744073709551615 : 0, 18446744073709551615 : 0, 13298249161030499122 : 2, 8476785086024304786 : 1, 10635280980612857307 : 0, 18446744073709551615 : 0, 15819195909892602934 : 3, 18446744073709551615 : 0},
                    target_classes_count = 2,
                    counter_denominator = 0,
                    ctr_mean_history = [catboost_ctr_mean_history(sum = 5.67526e-43, count = 200), catboost_ctr_mean_history(sum = 5.35296e-43, count = 185), catboost_ctr_mean_history(sum = 6.5861e-44, count = 25), catboost_ctr_mean_history(sum = 5.88545e-44, count = 20)],
                    ctr_total = [405, 200, 382, 185, 47, 25, 42, 20]
                ),
                2967152236118276031 :
                catboost_ctr_value_table(
                    index_hash_viewer = {18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 6224627116654630979 : 7, 11573438587213763396 : 22, 18446744073709551615 : 0, 17101173804660454342 : 17, 18446744073709551615 : 0, 11657819867759015432 : 11, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 6393917796782394636 : 12, 14263461143001875533 : 19, 11163849091633695884 : 16, 6248175807783154637 : 14, 18446744073709551615 : 0, 17065823527895547921 : 9, 18446744073709551615 : 0, 18446744073709551615 : 0, 9285730905987239764 : 2, 9333217753684751956 : 6, 18446744073709551615 : 0, 7250552042329582999 : 15, 884769640828481880 : 10, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 12053621606515615976 : 3, 5259193657535768425 : 25, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 5037148707809445423 : 24, 17404799155518766320 : 1, 12206670575402166065 : 18, 297213048422703282 : 23, 649394465998390256 : 21, 9639410528928078196 : 8, 18446744073709551615 : 0, 2029491910111058614 : 20, 17152135472155135863 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 14895836732857855098 : 13, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 16641887759105523838 : 4, 13597147059872299647 : 5},
                    target_classes_count = 2,
                    counter_denominator = 0,
                    ctr_mean_history = [catboost_ctr_mean_history(sum = 1.63952e-43, count = 60), catboost_ctr_mean_history(sum = 9.10844e-44, count = 30), catboost_ctr_mean_history(sum = 1.82169e-44, count = 5), catboost_ctr_mean_history(sum = 1.90577e-43, count = 65), catboost_ctr_mean_history(sum = 7.14662e-44, count = 25), catboost_ctr_mean_history(sum = 3.92364e-44, count = 15), catboost_ctr_mean_history(sum = 1.61149e-43, count = 55), catboost_ctr_mean_history(sum = 1.54143e-44, count = 5), catboost_ctr_mean_history(sum = 3.22299e-44, count = 10), catboost_ctr_mean_history(sum = 3.22299e-44, count = 10), catboost_ctr_mean_history(sum = 4.48416e-44, count = 15), catboost_ctr_mean_history(sum = 1.12104e-44, count = 5), catboost_ctr_mean_history(sum = 4.34403e-44, count = 15), catboost_ctr_mean_history(sum = 7.84727e-44, count = 30), catboost_ctr_mean_history(sum = 2.66247e-44, count = 10), catboost_ctr_mean_history(sum = 1.4013e-44, count = 5), catboost_ctr_mean_history(sum = 1.4013e-44, count = 5), catboost_ctr_mean_history(sum = 5.60519e-44, count = 20), catboost_ctr_mean_history(sum = 2.66247e-44, count = 10), catboost_ctr_mean_history(sum = 1.4013e-44, count = 5), catboost_ctr_mean_history(sum = 1.54143e-44, count = 5), catboost_ctr_mean_history(sum = 1.26117e-44, count = 5), catboost_ctr_mean_history(sum = 1.26117e-44, count = 5), catboost_ctr_mean_history(sum = 1.26117e-44, count = 5), catboost_ctr_mean_history(sum = 1.54143e-44, count = 5), catboost_ctr_mean_history(sum = 1.4013e-44, count = 5)],
                    ctr_total = [117, 60, 65, 30, 13, 5, 136, 65, 51, 25, 28, 15, 115, 55, 11, 5, 23, 10, 23, 10, 32, 15, 8, 5, 31, 15, 56, 30, 19, 10, 10, 5, 10, 5, 40, 20, 19, 10, 10, 5, 11, 5, 9, 5, 9, 5, 9, 5, 11, 5, 10, 5]
                ),
                4017420253906208354 :
                catboost_ctr_value_table(
                    index_hash_viewer = {11408518418460065552 : 2, 13145227228462528816 : 3, 13298249161030499122 : 0, 2190034355498382226 : 7, 16611854326249009919 : 5, 10327712190305553189 : 4, 10558605132285338166 : 6, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 6831873253736528415 : 1},
                    target_classes_count = 0,
                    counter_denominator = 602,
                    ctr_mean_history = [catboost_ctr_mean_history(sum = 8.43582e-43, count = 183), catboost_ctr_mean_history(sum = 3.82554e-43, count = 96), catboost_ctr_mean_history(sum = 2.10195e-44, count = 107), catboost_ctr_mean_history(sum = 2.24208e-44, count = 14)],
                    ctr_total = [602, 183, 273, 96, 15, 107, 16, 14]
                ),
                4017420253906208356 :
                catboost_ctr_value_table(
                    index_hash_viewer = {17065136431719192984 : 1, 2898661812660243433 : 2, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 9133869798769124269 : 0, 1782489728679982430 : 3, 18446744073709551615 : 0},
                    target_classes_count = 0,
                    counter_denominator = 632,
                    ctr_mean_history = [catboost_ctr_mean_history(sum = 8.43582e-43, count = 632), catboost_ctr_mean_history(sum = 6.02558e-44, count = 29)],
                    ctr_total = [602, 632, 43, 29]
                ),
                4017420253906208382 :
                catboost_ctr_value_table(
                    index_hash_viewer = {18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 6358669733266513619 : 4, 18446744073709551615 : 0, 18446744073709551615 : 0, 13930870666951278438 : 7, 12934556018471749143 : 3, 17915441895280059030 : 2, 15100093461579456313 : 0, 7057971120966422744 : 1, 6539882680990236120 : 5, 14635065122362832332 : 6, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0},
                    target_classes_count = 0,
                    counter_denominator = 674,
                    ctr_mean_history = [catboost_ctr_mean_history(sum = 3.50325e-43, count = 99), catboost_ctr_mean_history(sum = 4.2039e-44, count = 674), catboost_ctr_mean_history(sum = 6.72623e-44, count = 104), catboost_ctr_mean_history(sum = 1.02295e-43, count = 28)],
                    ctr_total = [250, 99, 30, 674, 48, 104, 73, 28]
                ),
                7558888334807778083 :
                catboost_ctr_value_table(
                    index_hash_viewer = {5558916251144255616 : 10, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 2540212062940934091 : 14, 18446744073709551615 : 0, 18446744073709551615 : 0, 10985440889843759246 : 6, 15310178098768449039 : 3, 18446744073709551615 : 0, 5346677840455676433 : 7, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 10993950797908579413 : 4, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 10290013285553720921 : 8, 18446744073709551615 : 0, 18446744073709551615 : 0, 7779578598086952988 : 5, 17172035025284458077 : 2, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 15716537924253224551 : 11, 18446744073709551615 : 0, 18446744073709551615 : 0, 10077774874865141738 : 16, 18446744073709551615 : 0, 18446744073709551615 : 0, 76259628058415277 : 13, 4400996836983105070 : 12, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 16255859102241020402 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 12510675632496418293 : 15, 3456387985984371766 : 9, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 6262853763499114108 : 1, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0},
                    target_classes_count = 2,
                    counter_denominator = 0,
                    ctr_mean_history = [catboost_ctr_mean_history(sum = 3.33509e-43, count = 106), catboost_ctr_mean_history(sum = 3.53127e-43, count = 112), catboost_ctr_mean_history(sum = 1.28919e-43, count = 43), catboost_ctr_mean_history(sum = 2.8026e-44, count = 0), catboost_ctr_mean_history(sum = 3.22299e-44, count = 18), catboost_ctr_mean_history(sum = 6.16571e-44, count = 25), catboost_ctr_mean_history(sum = 4.90454e-44, count = 36), catboost_ctr_mean_history(sum = 1.24716e-43, count = 41), catboost_ctr_mean_history(sum = 8.40779e-45, count = 2), catboost_ctr_mean_history(sum = 2.52234e-44, count = 12), catboost_ctr_mean_history(sum = 5.04467e-44, count = 18), catboost_ctr_mean_history(sum = 0, count = 1), catboost_ctr_mean_history(sum = 1.12104e-44, count = 1), catboost_ctr_mean_history(sum = 1.26117e-44, count = 13), catboost_ctr_mean_history(sum = 2.8026e-45, count = 2), catboost_ctr_mean_history(sum = 4.2039e-45, count = 0), catboost_ctr_mean_history(sum = 1.4013e-45, count = 0)],
                    ctr_total = [238, 106, 252, 112, 92, 43, 20, 0, 23, 18, 44, 25, 35, 36, 89, 41, 6, 2, 18, 12, 36, 18, 0, 1, 8, 1, 9, 13, 2, 2, 3, 0, 1, 0]
                ),
                8098218997410646123 :
                catboost_ctr_value_table(
                    index_hash_viewer = {18446744073709551615 : 0, 18446744073709551615 : 0, 776371771720638722 : 9, 869547726193403267 : 29, 18446744073709551615 : 0, 5965347285133772165 : 14, 18446744073709551615 : 0, 18446744073709551615 : 0, 764181604263929352 : 26, 18446744073709551615 : 0, 5859981163204298250 : 25, 5158906779608234122 : 34, 18446744073709551615 : 0, 18446744073709551615 : 0, 4626231359148631822 : 12, 5053540657678760207 : 42, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 7740005915729822739 : 17, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 10320058396305378842 : 21, 12823615307213482267 : 15, 18446744073709551615 : 0, 8581133024753637149 : 37, 18446744073709551615 : 0, 11589865503157815839 : 39, 12017174801687944224 : 33, 10214692274375904927 : 7, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 14585194765493489578 : 43, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 14479828643564015663 : 38, 17178326418385088944 : 5, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 11185059071492857657 : 19, 3008908881320357434 : 11, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 11079692949563383742 : 28, 18446744073709551615 : 0, 2996718713863648064 : 23, 18446744073709551615 : 0, 8092518272804016962 : 24, 8642786609826720579 : 13, 18446744073709551615 : 0, 18446744073709551615 : 0, 6858768468748350534 : 32, 7286077767278478919 : 36, 8537420487897246664 : 40, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 5612834928059577942 : 2, 12447229383975623639 : 3, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 5507468806130104027 : 4, 18446744073709551615 : 0, 18446744073709551615 : 0, 10696444319543237470 : 0, 18446744073709551615 : 0, 6453962037083392352 : 41, 18446744073709551615 : 0, 9462694515487571042 : 20, 9890003814017699427 : 35, 10591078197613763555 : 1, 6348595915153918437 : 22, 18446744073709551615 : 0, 16712365753163734375 : 30, 9357328393558097127 : 27, 9784637692088225512 : 16, 3911689575417255274 : 31, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 15051155430714844147 : 8, 18446744073709551615 : 0, 18446744073709551615 : 0, 13312230059163102454 : 18, 18446744073709551615 : 0, 14945789308785370232 : 6, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 881737893650112637 : 10, 18446744073709551615 : 0, 18446744073709551615 : 0},
                    target_classes_count = 2,
                    counter_denominator = 0,
                    ctr_mean_history = [catboost_ctr_mean_history(sum = 2.94273e-44, count = 11), catboost_ctr_mean_history(sum = 4.2039e-44, count = 14), catboost_ctr_mean_history(sum = 6.02558e-44, count = 16), catboost_ctr_mean_history(sum = 6.86636e-44, count = 27), catboost_ctr_mean_history(sum = 1.27518e-43, count = 48), catboost_ctr_mean_history(sum = 7.14662e-44, count = 15), catboost_ctr_mean_history(sum = 2.42425e-43, count = 60), catboost_ctr_mean_history(sum = 1.44334e-43, count = 62), catboost_ctr_mean_history(sum = 1.26117e-43, count = 34), catboost_ctr_mean_history(sum = 3.50325e-44, count = 16), catboost_ctr_mean_history(sum = 1.82169e-44, count = 8), catboost_ctr_mean_history(sum = 8.40779e-45, count = 3), catboost_ctr_mean_history(sum = 2.8026e-45, count = 2), catboost_ctr_mean_history(sum = 0, count = 2), catboost_ctr_mean_history(sum = 4.2039e-45, count = 4), catboost_ctr_mean_history(sum = 1.4013e-44, count = 8), catboost_ctr_mean_history(sum = 1.54143e-44, count = 1), catboost_ctr_mean_history(sum = 4.48416e-44, count = 13), catboost_ctr_mean_history(sum = 1.4013e-45, count = 1), catboost_ctr_mean_history(sum = 4.2039e-45, count = 1), catboost_ctr_mean_history(sum = 4.2039e-45, count = 1), catboost_ctr_mean_history(sum = 8.54792e-44, count = 45), catboost_ctr_mean_history(sum = 4.2039e-45, count = 5), catboost_ctr_mean_history(sum = 5.60519e-45, count = 1), catboost_ctr_mean_history(sum = 4.2039e-45, count = 3), catboost_ctr_mean_history(sum = 7.00649e-45, count = 5), catboost_ctr_mean_history(sum = 1.12104e-44, count = 3), catboost_ctr_mean_history(sum = 1.54143e-44, count = 1), catboost_ctr_mean_history(sum = 7.00649e-45, count = 6), catboost_ctr_mean_history(sum = 1.4013e-45, count = 0), catboost_ctr_mean_history(sum = 1.4013e-45, count = 0), catboost_ctr_mean_history(sum = 1.4013e-45, count = 1), catboost_ctr_mean_history(sum = 1.4013e-45, count = 1), catboost_ctr_mean_history(sum = 4.2039e-45, count = 1), catboost_ctr_mean_history(sum = 1.4013e-45, count = 2), catboost_ctr_mean_history(sum = 1.4013e-45, count = 2), catboost_ctr_mean_history(sum = 1.4013e-45, count = 0), catboost_ctr_mean_history(sum = 0, count = 1), catboost_ctr_mean_history(sum = 2.8026e-45, count = 2), catboost_ctr_mean_history(sum = 1.4013e-45, count = 0), catboost_ctr_mean_history(sum = 0, count = 1), catboost_ctr_mean_history(sum = 0, count = 1), catboost_ctr_mean_history(sum = 4.2039e-45, count = 0), catboost_ctr_mean_history(sum = 0, count = 2)],
                    ctr_total = [21, 11, 30, 14, 43, 16, 49, 27, 91, 48, 51, 15, 173, 60, 103, 62, 90, 34, 25, 16, 13, 8, 6, 3, 2, 2, 0, 2, 3, 4, 10, 8, 11, 1, 32, 13, 1, 1, 3, 1, 3, 1, 61, 45, 3, 5, 4, 1, 3, 3, 5, 5, 8, 3, 11, 1, 5, 6, 1, 0, 1, 0, 1, 1, 1, 1, 3, 1, 1, 2, 1, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1, 0, 1, 3, 0, 0, 2]
                ),
                9940746511847071822 :
                catboost_ctr_value_table(
                    index_hash_viewer = {18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 7909024348298811027 : 3, 1722430212858112196 : 5, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 6992848425255373352 : 6, 18446744073709551615 : 0, 3177927313889345722 : 1, 15438077252158198507 : 4, 1316070387373336684 : 2, 18446744073709551615 : 0, 18446744073709551615 : 0, 2261751390845908047 : 0},
                    target_classes_count = 0,
                    counter_denominator = 622,
                    ctr_mean_history = [catboost_ctr_mean_history(sum = 6.64215e-43, count = 622), catboost_ctr_mean_history(sum = 4.06377e-44, count = 82), catboost_ctr_mean_history(sum = 1.30321e-43, count = 1)],
                    ctr_total = [474, 622, 29, 82, 93, 1, 5]
                ),
                10348525076531600913 :
                catboost_ctr_value_table(
                    index_hash_viewer = {17758575028376910848 : 11, 18446744073709551615 : 0, 2320563433071537922 : 10, 2747872731601666307 : 8, 12174160717486921763 : 12, 17269960276427290661 : 7, 1500655527410687459 : 6, 18446744073709551615 : 0, 18446744073709551615 : 0, 16036210472371624233 : 5, 15216302566710773770 : 14, 16463519770901752618 : 15, 7443063683077456458 : 13, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 7909024348298811027 : 3, 18446744073709551615 : 0, 18446744073709551615 : 0, 16917447919353096438 : 1, 18446744073709551615 : 0, 18446744073709551615 : 0, 4042927989076824537 : 9, 3177927313889345722 : 2, 18446744073709551615 : 0, 18446744073709551615 : 0, 12186350884943631133 : 4, 3554313237127204350 : 0, 18446744073709551615 : 0},
                    target_classes_count = 2,
                    counter_denominator = 0,
                    ctr_mean_history = [catboost_ctr_mean_history(sum = 8.54792e-44, count = 33), catboost_ctr_mean_history(sum = 2.32616e-43, count = 77), catboost_ctr_mean_history(sum = 2.98477e-43, count = 134), catboost_ctr_mean_history(sum = 4.40008e-43, count = 109), catboost_ctr_mean_history(sum = 6.16571e-44, count = 27), catboost_ctr_mean_history(sum = 4.2039e-45, count = 3), catboost_ctr_mean_history(sum = 0, count = 3), catboost_ctr_mean_history(sum = 1.54143e-44, count = 12), catboost_ctr_mean_history(sum = 2.10195e-44, count = 4), catboost_ctr_mean_history(sum = 1.26117e-44, count = 8), catboost_ctr_mean_history(sum = 2.10195e-44, count = 2), catboost_ctr_mean_history(sum = 4.2039e-45, count = 7), catboost_ctr_mean_history(sum = 1.82169e-44, count = 4), catboost_ctr_mean_history(sum = 4.2039e-45, count = 4), catboost_ctr_mean_history(sum = 1.4013e-45, count = 1), catboost_ctr_mean_history(sum = 7.00649e-45, count = 2)],
                    ctr_total = [61, 33, 166, 77, 213, 134, 314, 109, 44, 27, 3, 3, 0, 3, 11, 12, 15, 4, 9, 8, 15, 2, 3, 7, 13, 4, 3, 4, 1, 1, 5, 2]
                ),
                10830621457829345063 :
                catboost_ctr_value_table(
                    index_hash_viewer = {18446744073709551615 : 0, 8910888603635805857 : 1, 18446744073709551615 : 0, 12396185522895743139 : 9, 18446744073709551615 : 0, 12894245683373443685 : 2, 3681731408748640006 : 7, 18446744073709551615 : 0, 4179791569226340552 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 11315668054030125903 : 11, 18446744073709551615 : 0, 18446744073709551615 : 0, 2601213939883022770 : 3, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 6584571019620660598 : 8, 18446744073709551615 : 0, 18446744073709551615 : 0, 16316860979183109081 : 6, 18446744073709551615 : 0, 18446744073709551615 : 0, 17127282557305208444 : 10, 18446744073709551615 : 0, 17625342717782908990 : 5, 8412828443158105311 : 4},
                    target_classes_count = 2,
                    counter_denominator = 0,
                    ctr_mean_history = [catboost_ctr_mean_history(sum = 5.42303e-43, count = 236), catboost_ctr_mean_history(sum = 4.41409e-43, count = 126), catboost_ctr_mean_history(sum = 6.02558e-44, count = 15), catboost_ctr_mean_history(sum = 4.2039e-44, count = 8), catboost_ctr_mean_history(sum = 2.66247e-44, count = 6), catboost_ctr_mean_history(sum = 4.48416e-44, count = 17), catboost_ctr_mean_history(sum = 4.34403e-44, count = 10), catboost_ctr_mean_history(sum = 1.82169e-44, count = 4), catboost_ctr_mean_history(sum = 4.2039e-45, count = 4), catboost_ctr_mean_history(sum = 1.4013e-45, count = 4), catboost_ctr_mean_history(sum = 1.4013e-45, count = 0), catboost_ctr_mean_history(sum = 1.4013e-45, count = 0)],
                    ctr_total = [387, 236, 315, 126, 43, 15, 30, 8, 19, 6, 32, 17, 31, 10, 13, 4, 3, 4, 1, 4, 1, 0, 1, 0]
                ),
                10893056215292204021 :
                catboost_ctr_value_table(
                    index_hash_viewer = {11377812271967932672 : 12, 18446744073709551615 : 0, 18446744073709551615 : 0, 6556271404544499203 : 56, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 8308789126131436562 : 11, 12985026549436206099 : 63, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 4246770052396703000 : 29, 4894197515971530008 : 55, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 5999287773983640359 : 0, 6646715237558467367 : 39, 5413906416350141481 : 20, 18446744073709551615 : 0, 18446744073709551615 : 0, 9483454416045242668 : 62, 2584696163823733805 : 49, 18446744073709551615 : 0, 18446744073709551615 : 0, 3715730886764732208 : 1, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 7166424137937078840 : 30, 18446744073709551615 : 0, 18446744073709551615 : 0, 11235972137632180027 : 38, 18446744073709551615 : 0, 18446744073709551615 : 0, 3751832527777172286 : 47, 5468248608351669567 : 5, 17962417091696789311 : 60, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 2053656998191763013 : 32, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 1268190739574175054 : 44, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 3806174719778700372 : 21, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18052860924710757475 : 37, 18446744073709551615 : 0, 18446744073709551615 : 0, 737151573942204262 : 9, 3808821809344079207 : 22, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 15769304037491849324 : 61, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 5561339530931016566 : 25, 18446744073709551615 : 0, 18446744073709551615 : 0, 1555078479391516025 : 3, 18446744073709551615 : 0, 13979060011959151483 : 19, 2146747920771110012 : 59, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 3307596200978453384 : 6, 18446744073709551615 : 0, 15731577733546088842 : 18, 18446744073709551615 : 0, 3162292756859789452 : 51, 18446744073709551615 : 0, 18339748664528098446 : 4, 18446744073709551615 : 0, 12316986123386182288 : 28, 18446744073709551615 : 0, 18446744073709551615 : 0, 13448020846327180691 : 10, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 513443763743137688 : 40, 18446744073709551615 : 0, 18446744073709551615 : 0, 4914810478446726811 : 34, 16898714097499527323 : 46, 1645522312405484189 : 31, 18446744073709551615 : 0, 14069503844973119647 : 52, 15270725518691602336 : 13, 13484122487339620769 : 42, 15200538567914118050 : 7, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 11785946957754211496 : 50, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 17023243240278539695 : 14, 3252736589873757616 : 58, 11000480699136623537 : 43, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 13608651630118633141 : 8, 18446744073709551615 : 0, 13538464679341148855 : 27, 18446744073709551615 : 0, 18446744073709551615 : 0, 8716923811917715386 : 57, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 14229090803043223999 : 17, 18446744073709551615 : 0, 18446744073709551615 : 0, 183713444037261506 : 16, 12167617063090062018 : 64, 15361169351705570500 : 48, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 10469441533504652745 : 15, 18197908530192345801 : 54, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 1503682178069731544 : 36, 15293629490493465049 : 23, 18446744073709551615 : 0, 18446744073709551615 : 0, 11287368438953964508 : 45, 18446744073709551615 : 0, 16535834641619376606 : 26, 8807367644931683550 : 41, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 13039886160540901867 : 2, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 9625294550380995313 : 35, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 10245733723305586171 : 53, 18446744073709551615 : 0, 18446744073709551615 : 0, 14647100438009175294 : 24, 15219329217369817855 : 33},
                    target_classes_count = 2,
                    counter_denominator = 0,
                    ctr_mean_history = [catboost_ctr_mean_history(sum = 3.08286e-44, count = 16), catboost_ctr_mean_history(sum = 5.46506e-44, count = 11), catboost_ctr_mean_history(sum = 3.04082e-43, count = 127), catboost_ctr_mean_history(sum = 8.82818e-44, count = 6), catboost_ctr_mean_history(sum = 2.8026e-44, count = 4), catboost_ctr_mean_history(sum = 8.82818e-44, count = 43), catboost_ctr_mean_history(sum = 1.65353e-43, count = 63), catboost_ctr_mean_history(sum = 9.80909e-44, count = 35), catboost_ctr_mean_history(sum = 2.8026e-45, count = 1), catboost_ctr_mean_history(sum = 5.60519e-45, count = 3), catboost_ctr_mean_history(sum = 1.26117e-44, count = 2), catboost_ctr_mean_history(sum = 3.92364e-44, count = 21), catboost_ctr_mean_history(sum = 2.10195e-44, count = 5), catboost_ctr_mean_history(sum = 1.4013e-44, count = 1), catboost_ctr_mean_history(sum = 2.94273e-44, count = 6), catboost_ctr_mean_history(sum = 9.80909e-45, count = 3), catboost_ctr_mean_history(sum = 1.4013e-45, count = 0), catboost_ctr_mean_history(sum = 0, count = 1), catboost_ctr_mean_history(sum = 2.8026e-44, count = 10), catboost_ctr_mean_history(sum = 8.40779e-45, count = 2), catboost_ctr_mean_history(sum = 7.00649e-45, count = 1), catboost_ctr_mean_history(sum = 1.26117e-44, count = 1), catboost_ctr_mean_history(sum = 1.4013e-45, count = 3), catboost_ctr_mean_history(sum = 8.40779e-45, count = 8), catboost_ctr_mean_history(sum = 9.80909e-45, count = 2), catboost_ctr_mean_history(sum = 5.60519e-45, count = 4), catboost_ctr_mean_history(sum = 1.4013e-45, count = 1), catboost_ctr_mean_history(sum = 5.60519e-45, count = 1), catboost_ctr_mean_history(sum = 4.2039e-45, count = 0), catboost_ctr_mean_history(sum = 2.24208e-44, count = 8), catboost_ctr_mean_history(sum = 9.80909e-45, count = 1), catboost_ctr_mean_history(sum = 1.68156e-44, count = 1), catboost_ctr_mean_history(sum = 4.2039e-45, count = 3), catboost_ctr_mean_history(sum = 2.8026e-45, count = 0), catboost_ctr_mean_history(sum = 7.00649e-45, count = 3), catboost_ctr_mean_history(sum = 2.8026e-45, count = 3), catboost_ctr_mean_history(sum = 8.40779e-45, count = 3), catboost_ctr_mean_history(sum = 0, count = 1), catboost_ctr_mean_history(sum = 4.2039e-45, count = 2), catboost_ctr_mean_history(sum = 0, count = 1), catboost_ctr_mean_history(sum = 1.4013e-45, count = 2), catboost_ctr_mean_history(sum = 1.4013e-45, count = 0), catboost_ctr_mean_history(sum = 1.4013e-45, count = 0), catboost_ctr_mean_history(sum = 2.8026e-45, count = 1), catboost_ctr_mean_history(sum = 1.4013e-45, count = 3), catboost_ctr_mean_history(sum = 2.10195e-44, count = 1), catboost_ctr_mean_history(sum = 5.60519e-45, count = 3), catboost_ctr_mean_history(sum = 2.8026e-45, count = 1), catboost_ctr_mean_history(sum = 4.2039e-45, count = 1), catboost_ctr_mean_history(sum = 2.8026e-45, count = 1), catboost_ctr_mean_history(sum = 1.4013e-45, count = 0), catboost_ctr_mean_history(sum = 4.2039e-45, count = 0), catboost_ctr_mean_history(sum = 0, count = 1), catboost_ctr_mean_history(sum = 0, count = 1), catboost_ctr_mean_history(sum = 2.8026e-45, count = 2), catboost_ctr_mean_history(sum = 1.4013e-45, count = 0), catboost_ctr_mean_history(sum = 0, count = 2), catboost_ctr_mean_history(sum = 0, count = 1), catboost_ctr_mean_history(sum = 1.4013e-45, count = 0), catboost_ctr_mean_history(sum = 1.4013e-45, count = 0), catboost_ctr_mean_history(sum = 0, count = 2), catboost_ctr_mean_history(sum = 0, count = 1), catboost_ctr_mean_history(sum = 2.8026e-45, count = 0), catboost_ctr_mean_history(sum = 1.4013e-45, count = 0), catboost_ctr_mean_history(sum = 1.4013e-45, count = 0)],
                    ctr_total = [22, 16, 39, 11, 217, 127, 63, 6, 20, 4, 63, 43, 118, 63, 70, 35, 2, 1, 4, 3, 9, 2, 28, 21, 15, 5, 10, 1, 21, 6, 7, 3, 1, 0, 0, 1, 20, 10, 6, 2, 5, 1, 9, 1, 1, 3, 6, 8, 7, 2, 4, 4, 1, 1, 4, 1, 3, 0, 16, 8, 7, 1, 12, 1, 3, 3, 2, 0, 5, 3, 2, 3, 6, 3, 0, 1, 3, 2, 0, 1, 1, 2, 1, 0, 1, 0, 2, 1, 1, 3, 15, 1, 4, 3, 2, 1, 3, 1, 2, 1, 1, 0, 3, 0, 0, 1, 0, 1, 2, 2, 1, 0, 0, 2, 0, 1, 1, 0, 1, 0, 0, 2, 0, 1, 2, 0, 1, 0, 1, 0]
                ),
                13402086886675490614 :
                catboost_ctr_value_table(
                    index_hash_viewer = {18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 13016222326956812547 : 2, 16155915839378581892 : 21, 18446744073709551615 : 0, 16711280572381621894 : 3, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 2710364690822013454 : 6, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 14768740048543749906 : 26, 17908433560965519251 : 34, 18446744073709551615 : 0, 17054220259007637 : 25, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 14493841950805612697 : 32, 18446744073709551615 : 0, 15049206683808652699 : 10, 18446744073709551615 : 0, 4462882412408950813 : 5, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 1048290802249044259 : 7, 6978990612819173411 : 23, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 16246359672392550056 : 31, 18446744073709551615 : 0, 10694939135792143914 : 0, 16801724405395590058 : 18, 11424818804969116587 : 1, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 2800808523835981618 : 15, 8731508334406110770 : 20, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 5316916724246204216 : 30, 18446744073709551615 : 0, 13177336526556053946 : 9, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 9032865247219174719 : 37, 9762744916396147392 : 27, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 7069434445833141575 : 19, 962649176229695431 : 11, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 11515262637983084751 : 16, 18446744073709551615 : 0, 5963842101382678609 : 14, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 2715166897816632790 : 35, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 2995633533081535583 : 29, 7716359822969615968 : 24, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 4301768212809709414 : 12, 7441461725231478759 : 4, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 14678296215529781742 : 17, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 1333559644508566388 : 36, 6054285934396646773 : 22, 9193979446818416118 : 33, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 5779387836658509564 : 13, 16430813937116719101 : 8, 11710087647228638716 : 28, 18446744073709551615 : 0},
                    target_classes_count = 2,
                    counter_denominator = 0,
                    ctr_mean_history = [catboost_ctr_mean_history(sum = 1.12104e-44, count = 3), catboost_ctr_mean_history(sum = 9.10844e-44, count = 39), catboost_ctr_mean_history(sum = 5.60519e-45, count = 3), catboost_ctr_mean_history(sum = 9.66896e-44, count = 34), catboost_ctr_mean_history(sum = 3.36312e-44, count = 6), catboost_ctr_mean_history(sum = 4.2039e-44, count = 12), catboost_ctr_mean_history(sum = 2.31214e-43, count = 111), catboost_ctr_mean_history(sum = 1.35926e-43, count = 35), catboost_ctr_mean_history(sum = 7.00649e-45, count = 2), catboost_ctr_mean_history(sum = 1.96182e-44, count = 3), catboost_ctr_mean_history(sum = 6.30584e-44, count = 19), catboost_ctr_mean_history(sum = 7.00649e-45, count = 2), catboost_ctr_mean_history(sum = 7.84727e-44, count = 27), catboost_ctr_mean_history(sum = 7.00649e-45, count = 2), catboost_ctr_mean_history(sum = 1.45735e-43, count = 67), catboost_ctr_mean_history(sum = 5.04467e-44, count = 9), catboost_ctr_mean_history(sum = 5.60519e-45, count = 0), catboost_ctr_mean_history(sum = 2.52234e-44, count = 18), catboost_ctr_mean_history(sum = 2.8026e-45, count = 1), catboost_ctr_mean_history(sum = 2.8026e-45, count = 0), catboost_ctr_mean_history(sum = 9.80909e-45, count = 1), catboost_ctr_mean_history(sum = 2.66247e-44, count = 3), catboost_ctr_mean_history(sum = 2.10195e-44, count = 2), catboost_ctr_mean_history(sum = 1.96182e-44, count = 14), catboost_ctr_mean_history(sum = 2.66247e-44, count = 6), catboost_ctr_mean_history(sum = 1.68156e-44, count = 2), catboost_ctr_mean_history(sum = 2.8026e-45, count = 0), catboost_ctr_mean_history(sum = 5.60519e-45, count = 2), catboost_ctr_mean_history(sum = 1.4013e-45, count = 0), catboost_ctr_mean_history(sum = 4.2039e-45, count = 2), catboost_ctr_mean_history(sum = 8.40779e-45, count = 1), catboost_ctr_mean_history(sum = 1.4013e-45, count = 1), catboost_ctr_mean_history(sum = 4.2039e-45, count = 0), catboost_ctr_mean_history(sum = 2.8026e-45, count = 2), catboost_ctr_mean_history(sum = 4.2039e-45, count = 1), catboost_ctr_mean_history(sum = 2.8026e-45, count = 0), catboost_ctr_mean_history(sum = 2.8026e-45, count = 0), catboost_ctr_mean_history(sum = 4.2039e-45, count = 0)],
                    ctr_total = [8, 3, 65, 39, 4, 3, 69, 34, 24, 6, 30, 12, 165, 111, 97, 35, 5, 2, 14, 3, 45, 19, 5, 2, 56, 27, 5, 2, 104, 67, 36, 9, 4, 0, 18, 18, 2, 1, 2, 0, 7, 1, 19, 3, 15, 2, 14, 14, 19, 6, 12, 2, 2, 0, 4, 2, 1, 0, 3, 2, 6, 1, 1, 1, 3, 0, 2, 2, 3, 1, 2, 0, 2, 0, 3, 0]
                ),
                13483510505149687964 :
                catboost_ctr_value_table(
                    index_hash_viewer = {18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 1001956115616524071 : 11, 18446744073709551615 : 0, 17461149793312827177 : 5, 5090282457277789641 : 9, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 14717603154916610382 : 13, 18446744073709551615 : 0, 12730052758903361872 : 3, 359185422868324336 : 4, 18446744073709551615 : 0, 7909024348298811027 : 1, 5216554580017666324 : 8, 10991183140737460596 : 10, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 14870298803386317977 : 6, 9698137830499409562 : 12, 485457545608201019 : 2, 6260086106327995291 : 7, 3177927313889345722 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0},
                    target_classes_count = 2,
                    counter_denominator = 0,
                    ctr_mean_history = [catboost_ctr_mean_history(sum = 4.76441e-43, count = 184), catboost_ctr_mean_history(sum = 8.68805e-44, count = 16), catboost_ctr_mean_history(sum = 8.26766e-44, count = 36), catboost_ctr_mean_history(sum = 1.23314e-43, count = 51), catboost_ctr_mean_history(sum = 5.04467e-44, count = 24), catboost_ctr_mean_history(sum = 1.33123e-43, count = 39), catboost_ctr_mean_history(sum = 1.4013e-44, count = 5), catboost_ctr_mean_history(sum = 5.88545e-44, count = 20), catboost_ctr_mean_history(sum = 8.96831e-44, count = 24), catboost_ctr_mean_history(sum = 4.2039e-44, count = 6), catboost_ctr_mean_history(sum = 4.2039e-44, count = 15), catboost_ctr_mean_history(sum = 8.40779e-45, count = 2), catboost_ctr_mean_history(sum = 1.26117e-44, count = 5), catboost_ctr_mean_history(sum = 7.00649e-45, count = 3)],
                    ctr_total = [340, 184, 62, 16, 59, 36, 88, 51, 36, 24, 95, 39, 10, 5, 42, 20, 64, 24, 30, 6, 30, 15, 6, 2, 9, 5, 5, 3]
                ),
                15479591837421400311 :
                catboost_ctr_value_table(
                    index_hash_viewer = {18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 13885405989083034821 : 15, 15023709027280503046 : 24, 18446744073709551615 : 0, 18446744073709551615 : 0, 9548032201132622665 : 3, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 15955680891689812879 : 21, 17597652129870228048 : 17, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 690033744519841108 : 23, 18446744073709551615 : 0, 12513809762406922518 : 18, 9346530674353300310 : 2, 8297211759943714390 : 6, 18446744073709551615 : 0, 7792047404027929690 : 11, 18446744073709551615 : 0, 10309320505126826204 : 5, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 15166338168962853154 : 20, 5287128114912208546 : 14, 12314384665358725603 : 13, 10682068811785204261 : 0, 4738003540888763941 : 19, 9814942552912837863 : 9, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 10888700276461045612 : 25, 18446744073709551615 : 0, 5103546604648789806 : 27, 18446744073709551615 : 0, 8426528796155665200 : 7, 9771906270766711409 : 1, 9412388053053097329 : 22, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 10167850754746614262 : 8, 10814866093235389303 : 4, 18446744073709551615 : 0, 8644872339025946489 : 10, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 6028184405653590397 : 12, 610398133103980733 : 26, 12698550724655177469 : 16},
                    target_classes_count = 2,
                    counter_denominator = 0,
                    ctr_mean_history = [catboost_ctr_mean_history(sum = 1.63952e-43, count = 60), catboost_ctr_mean_history(sum = 7.56701e-44, count = 25), catboost_ctr_mean_history(sum = 1.82169e-44, count = 5), catboost_ctr_mean_history(sum = 1.90577e-43, count = 65), catboost_ctr_mean_history(sum = 7.14662e-44, count = 25), catboost_ctr_mean_history(sum = 3.92364e-44, count = 15), catboost_ctr_mean_history(sum = 1.61149e-43, count = 55), catboost_ctr_mean_history(sum = 1.54143e-44, count = 5), catboost_ctr_mean_history(sum = 3.22299e-44, count = 10), catboost_ctr_mean_history(sum = 3.22299e-44, count = 10), catboost_ctr_mean_history(sum = 4.48416e-44, count = 15), catboost_ctr_mean_history(sum = 1.12104e-44, count = 5), catboost_ctr_mean_history(sum = 4.34403e-44, count = 15), catboost_ctr_mean_history(sum = 4.48416e-44, count = 15), catboost_ctr_mean_history(sum = 2.66247e-44, count = 10), catboost_ctr_mean_history(sum = 1.4013e-44, count = 5), catboost_ctr_mean_history(sum = 1.4013e-44, count = 5), catboost_ctr_mean_history(sum = 5.60519e-44, count = 20), catboost_ctr_mean_history(sum = 2.66247e-44, count = 10), catboost_ctr_mean_history(sum = 1.54143e-44, count = 5), catboost_ctr_mean_history(sum = 1.4013e-44, count = 5), catboost_ctr_mean_history(sum = 1.54143e-44, count = 5), catboost_ctr_mean_history(sum = 1.26117e-44, count = 5), catboost_ctr_mean_history(sum = 3.36312e-44, count = 15), catboost_ctr_mean_history(sum = 1.26117e-44, count = 5), catboost_ctr_mean_history(sum = 1.26117e-44, count = 5), catboost_ctr_mean_history(sum = 1.54143e-44, count = 5), catboost_ctr_mean_history(sum = 1.4013e-44, count = 5)],
                    ctr_total = [117, 60, 54, 25, 13, 5, 136, 65, 51, 25, 28, 15, 115, 55, 11, 5, 23, 10, 23, 10, 32, 15, 8, 5, 31, 15, 32, 15, 19, 10, 10, 5, 10, 5, 40, 20, 19, 10, 11, 5, 10, 5, 11, 5, 9, 5, 24, 15, 9, 5, 9, 5, 11, 5, 10, 5]
                ),
                15479591837583285582 :
                catboost_ctr_value_table(
                    index_hash_viewer = {18446744073709551615 : 0, 10181636158326077953 : 16, 7354892958594823809 : 28, 12059869219097531010 : 29, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 14313563968994693127 : 8, 18446744073709551615 : 0, 938439194699985801 : 22, 11773270356936769802 : 5, 14409518123939935626 : 34, 12326508867999623052 : 17, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 10779263549133801623 : 33, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 5889073975872140710 : 15, 17251697007493464615 : 3, 2320752351585407271 : 7, 18446744073709551615 : 0, 18446744073709551615 : 0, 10114847496879305771 : 2, 5133961620070995884 : 19, 926215037233809068 : 30, 18446744073709551615 : 0, 18446744073709551615 : 0, 11095566733674521008 : 25, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 1855724012368783290 : 24, 18446744073709551615 : 0, 18446744073709551615 : 0, 16018246838804170045 : 37, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 13335909949569924549 : 23, 12207285644705738694 : 12, 18446744073709551615 : 0, 18446744073709551615 : 0, 12334009144357945545 : 21, 300907032753977546 : 36, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 2183646953171369682 : 0, 18446744073709551615 : 0, 15596118074541181908 : 11, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 6707115591885309530 : 13, 18446744073709551615 : 0, 2107661989328163676 : 10, 15578740918568113501 : 32, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 15588636106008278753 : 9, 15878262018755485026 : 26, 10897376141947175139 : 6, 3527695597308982500 : 4, 1718618613954745701 : 20, 18446744073709551615 : 0, 18446744073709551615 : 0, 12293879486846815080 : 14, 3773798363768725352 : 27, 10810317445327570792 : 35, 4995749886922186472 : 18, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 15113712579351489520 : 31, 12588268686267887729 : 1, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0, 18446744073709551615 : 0},
                    target_classes_count = 2,
                    counter_denominator = 0,
                    ctr_mean_history = [catboost_ctr_mean_history(sum = 5.74532e-44, count = 20), catboost_ctr_mean_history(sum = 7.84727e-44, count = 30), catboost_ctr_mean_history(sum = 1.54143e-44, count = 5), catboost_ctr_mean_history(sum = 1.82169e-44, count = 5), catboost_ctr_mean_history(sum = 1.90577e-43, count = 65), catboost_ctr_mean_history(sum = 7.14662e-44, count = 25), catboost_ctr_mean_history(sum = 2.66247e-44, count = 10), catboost_ctr_mean_history(sum = 7.42688e-44, count = 25), catboost_ctr_mean_history(sum = 1.54143e-44, count = 5), catboost_ctr_mean_history(sum = 3.22299e-44, count = 10), catboost_ctr_mean_history(sum = 1.82169e-44, count = 5), catboost_ctr_mean_history(sum = 4.48416e-44, count = 15), catboost_ctr_mean_history(sum = 7.14662e-44, count = 25), catboost_ctr_mean_history(sum = 1.12104e-44, count = 5), catboost_ctr_mean_history(sum = 4.34403e-44, count = 15), catboost_ctr_mean_history(sum = 4.48416e-44, count = 15), catboost_ctr_mean_history(sum = 2.66247e-44, count = 10), catboost_ctr_mean_history(sum = 1.4013e-44, count = 5), catboost_ctr_mean_history(sum = 1.4013e-44, count = 5), catboost_ctr_mean_history(sum = 6.02558e-44, count = 20), catboost_ctr_mean_history(sum = 2.8026e-44, count = 10), catboost_ctr_mean_history(sum = 3.08286e-44, count = 10), catboost_ctr_mean_history(sum = 1.4013e-44, count = 5), catboost_ctr_mean_history(sum = 2.66247e-44, count = 10), catboost_ctr_mean_history(sum = 1.54143e-44, count = 5), catboost_ctr_mean_history(sum = 1.54143e-44, count = 5), catboost_ctr_mean_history(sum = 1.26117e-44, count = 5), catboost_ctr_mean_history(sum = 2.52234e-44, count = 10), catboost_ctr_mean_history(sum = 1.4013e-44, count = 5), catboost_ctr_mean_history(sum = 1.54143e-44, count = 5), catboost_ctr_mean_history(sum = 1.26117e-44, count = 5), catboost_ctr_mean_history(sum = 1.12104e-44, count = 5), catboost_ctr_mean_history(sum = 1.12104e-44, count = 5), catboost_ctr_mean_history(sum = 1.26117e-44, count = 5), catboost_ctr_mean_history(sum = 1.12104e-44, count = 5), catboost_ctr_mean_history(sum = 1.26117e-44, count = 5), catboost_ctr_mean_history(sum = 1.54143e-44, count = 5), catboost_ctr_mean_history(sum = 1.4013e-44, count = 5)],
                    ctr_total = [41, 20, 56, 30, 11, 5, 13, 5, 136, 65, 51, 25, 19, 10, 53, 25, 11, 5, 23, 10, 13, 5, 32, 15, 51, 25, 8, 5, 31, 15, 32, 15, 19, 10, 10, 5, 10, 5, 43, 20, 20, 10, 22, 10, 10, 5, 19, 10, 11, 5, 11, 5, 9, 5, 18, 10, 10, 5, 11, 5, 9, 5, 8, 5, 8, 5, 9, 5, 8, 5, 9, 5, 11, 5, 10, 5]
                )
            }
        )
    )


### Routines to compute CTRs

def calc_hash(a, b):
    max_int = 0xffFFffFFffFFffFF
    MAGIC_MULT = 0x4906ba494954cb65
    return (MAGIC_MULT * ((a + MAGIC_MULT * b) & max_int)) & max_int


def calc_hashes(binarized_features, hashed_cat_features, transposed_cat_feature_indexes, binarized_feature_indexes):
    result = 0
    for cat_feature_index in transposed_cat_feature_indexes:
        result = calc_hash(result, hashed_cat_features[cat_feature_index])
    for bin_feature_index in binarized_feature_indexes:
        binary_feature = binarized_features[bin_feature_index.bin_index]
        if not(bin_feature_index.check_value_equal):
            result = calc_hash(result, 1 if (binary_feature >= bin_feature_index.value) else 0)
        else:
            result = calc_hash(result, 1 if (binary_feature == bin_feature_index.value) else 0)
    return result


def calc_ctrs(model_ctrs, binarized_features, hashed_cat_features, result):
    ctr_hash = 0
    result_index = 0

    for i in range(len(model_ctrs.compressed_model_ctrs)):
        proj = model_ctrs.compressed_model_ctrs[i].projection
        ctr_hash = calc_hashes(binarized_features, hashed_cat_features, proj.transposed_cat_feature_indexes, proj.binarized_indexes)
        for j in range(len(model_ctrs.compressed_model_ctrs[i].model_ctrs)):
            ctr = model_ctrs.compressed_model_ctrs[i].model_ctrs[j]
            learn_ctr = model_ctrs.ctr_data.learn_ctrs[ctr.base_hash]
            ctr_type = ctr.base_ctr_type
            bucket = learn_ctr.resolve_hash_index(ctr_hash)
            if bucket is None:
                result[result_index] = ctr.calc(0, 0)
            else:
                if ctr_type == "BinarizedTargetMeanValue" or ctr_type == "FloatTargetMeanValue":
                    ctr_mean_history = learn_ctr.ctr_mean_history[bucket]
                    result[result_index] = ctr.calc(ctr_mean_history.sum, ctr_mean_history.count)
                elif ctr_type == "Counter" or ctr_type == "FeatureFreq":
                    ctr_total = learn_ctr.ctr_total
                    denominator = learn_ctr.counter_denominator
                    result[result_index] = ctr.calc(ctr_total[bucket], denominator)
                elif ctr_type == "Buckets":
                    ctr_history = learn_ctr.ctr_total
                    target_classes_count = learn_ctr.target_classes_count
                    total_count = 0
                    good_count = ctr_history[bucket * target_classes_count + ctr.target_border_idx];
                    for class_id in range(target_classes_count):
                        total_count += ctr_history[bucket * target_classes_count + class_id]
                    result[result_index] = ctr.calc(good_count, total_count)
                else:
                    ctr_history = learn_ctr.ctr_total;
                    target_classes_count = learn_ctr.target_classes_count;

                    if target_classes_count > 2:
                        good_count = 0
                        total_count = 0
                        for class_id in range(ctr.target_border_idx + 1):
                            total_count += ctr_history[bucket * target_classes_count + class_id]
                        for class_id in range(ctr.target_border_idx + 1, target_classes_count):
                            good_count += ctr_history[bucket * target_classes_count + class_id]
                        total_count += good_count;
                        result[result_index] = ctr.calc(good_count, total_count);
                    else:
                        result[result_index] = ctr.calc(ctr_history[bucket * 2 + 1], ctr_history[bucket * 2] + ctr_history[bucket * 2 + 1])
            result_index += 1





cat_features_hashes = {
    "ANGERS": -2146389850,
    "Antoine TRIHOLLET": -2139824373,
    "A. GUZZINATI": -2138243381,
    "Mme C. DE SOETE": -2137736590,
    "R. WESTERINK": -2112846405,
    "CLAIREFONTAINE": -2107126503,
    "A.W. BOSSCHA": -2106832948,
    "G. HOUEL": -2103592792,
    "CH. CUILLER": -2097063918,
    "F. HEON": -2085929672,
    "MME J.DUPONT-FAHN": -2082584627,
    "A.WOHLER": -2082436962,
    "K. DEPUYDT": -2077808276,
    "M. VERVA": -2074344567,
    "C. GAZENGEL": -2059255920,
    "J.W. HALLAIS": -2051679330,
    "M.ROLLAND (S)": -2048654616,
    "M.VELON": -2048357909,
    "DEFERRE_ANTERIEURS_PROTEGE_POSTERIEURS": -2046703854,
    "M.SEIDL": -2044279265,
    "C.PRICHARD": -2040850940,
    "Julien RAFFESTIN": -2035268015,
    "RL.MOORE": -2031135135,
    "Mme Sabine KAGEBRANT": -2028505544,
    "E.CORALLO": -2027104211,
    "H.JOURNIAC": -2024422423,
    "WM.LORDAN": -2021916596,
    "TH. BORDERIE": -2020756900,
    "F. GUINHUT": -2018399906,
    "M.ZATLOUKAL": -2012967677,
    "Mme M. LEMONNIER": -2012467262,
    "P.CHEYER": -2009536435,
    "A. VANBERGHEN": -2008945772,
    "JOHN & THADY GOSDEN": -2008146762,
    "Mlle A.M. SOUDAIN": -2006763765,
    "DIEPPE": -2001818344,
    "Ph. GENDRY": -2000961713,
    "M.BARATTI (S)": -2000861748,
    "G.RICHARD": -1995534174,
    "J. FOIN": -1992043871,
    "C. RAIMBAUD": -1983162854,
    "L. FERRO": -1975818436,
    "F.NICOLLE": -1973700922,
    "PSF STANDARD": -1972911066,
    "K.TAVARES (S)": -1970789512,
    "G.MEUNIER": -1967314239,
    "V. SAUSSAYE": -1959547790,
    "MME D.SCHOENHERR": -1959303522,
    "MME L.HEBRARD DE VEYRINAS": -1951428910,
    "J. HUGUET": -1949304771,
    "L.MORRIS": -1942433423,
    "THO .JOURNIAC": -1939904341,
    "H.E. BONDO": -1930902089,
    "B. GUILLOT": -1930801919,
    "B.LE CLERC": -1924745738,
    "S. MARMION": -1916314199,
    "JM.BEGUIGNE": -1916221218,
    "E.ALLAIRE (S)": -1912558339,
    "T. CALO": -1909055724,
    "F.VALLE SKAR": -1907264694,
    "Q.SAMARIA": -1892112130,
    "V. RAIMBAULT": -1885972278,
    "R. BERNIER": -1869891719,
    "CH. CHALON": -1863597685,
    "D. BETHOUART": -1861518745,
    "L.CARBERRY (S)": -1849388028,
    "LAVAL": -1844561772,
    "M.BLANCPAIN (S)": -1842094598,
    "N.PAYSAN": -1841420197,
    "Y.ROUSSET": -1837945148,
    "O. POTIER": -1829414103,
    "L.BAUDRON (S)": -1822781200,
    "Ch. HENRY": -1812758812,
    "A. LEDUC": -1811331972,
    "C.ESCUDER": -1806637669,
    "C.POIRIER": -1796710634,
    "ParisLongchamp": -1793829080,
    "G. CASTEL": -1793087846,
    "F. CLOZIER": -1792839282,
    "DEFERRE_ANTERIEURS": -1792185344,
    "N.R. BROSSARD": -1789847313,
    "HERBE": -1785878487,
    "P.A. DELACOUR": -1782345522,
    "TH. CHALON": -1775277307,
    "B. PITON": -1774074145,
    "A. DUPERCHE": -1773132773,
    "CD.HAYES": -1772763837,
    "N.FERREIRA": -1770881931,
    "J.PH. DUCHER": -1761208213,
    "L.BLANCHET (S)": -1758460753,
    "COMPIEGNE": -1756266578,
    "CH. FEYTE": -1751972250,
    "D. BARANGER": -1741010590,
    "F. MARTY": -1740586101,
    "ROB.COLLET (S)": -1734692194,
    "A.LE CLERC (S)": -1733936608,
    "CH. CLIN": -1725929839,
    "D. BEKAERT": -1712577927,
    "A. TINTILLIER": -1708880660,
    "R. DERIEUX": -1699083882,
    "L. CHARBONNEL": -1695995607,
    "St\xC3\xA9. Ent. Etienne DUBOIS": -1694346675,
    "C.LEE": -1694124330,
    "G. CURENS": -1683800880,
    "P.VOVCENKO": -1682389049,
    "G.FAIVRE-PICON": -1679911150,
    "LIGNE_DROITE": -1675596250,
    "S.NIGGE (S)": -1667833364,
    "Bon souple": -1657963120,
    "J.CLAUDIC": -1657348091,
    "A.RENARD": -1656293830,
    "PROTEGE_ANTERIEURS_DEFERRRE_POSTERIEURS": -1654604247,
    "VINCENNES": -1648799628,
    "K.KEREKES": -1648777611,
    "ED.MONFORT (S)": -1644091228,
    "F. HAREL": -1642611364,
    "A.MEROU": -1633005188,
    "LYON-PARILLY": -1627565803,
    "E.ANDIGNE D'": -1623097537,
    "OEILLERES_CLASSIQUE": -1616715418,
    "Y.BARBEROT (S)": -1600042195,
    "L.BERNHARDT": -1598695567,
    "Antonin ANDRE": -1595118547,
    "D. THOMAIN": -1591787725,
    "CH.A. MALLET": -1587815550,
    "TANGUY DEVOUASSOUX": -1587309273,
    "G. FOURNIGAULT": -1584963457,
    "B. ROCHARD": -1578120625,
    "G. CELIS": -1577388942,
    "JP.GAUVIN (S)": -1568883482,
    "M.GRANDIN": -1568629646,
    "P. GERAY": -1567754919,
    "E. SZIRMAY": -1565398180,
    "L. LALANDE": -1562931679,
    "E. PLANCHENAULT": -1560669006,
    "J.CH. PITON": -1557766926,
    "D. KUMPEN": -1557441972,
    "FR.MONFORT (S)": -1552504779,
    "C. ENAULT": -1536822032,
    "POSITIF": -1534356441,
    "M.WALDHAUSER": -1526594526,
    "MICKAEL CORMY": -1522403170,
    "F.CARNEVALI": -1514290992,
    "S. BOURLIER": -1507761442,
    "Renaud JULIEN": -1506885067,
    "H.LEBOUC": -1501246207,
    "S.TISON": -1499766016,
    "J.PH. RAFFEGEAU": -1496043391,
    "D. DE JESUS REIS": -1490197047,
    "LAGENESTE & MACAIRE (S)": -1490164872,
    "TH. BEAUCHENE": -1489428618,
    "T.BEAURAIN": -1482236941,
    "A.POUCHIN": -1474846159,
    "A. PILLON": -1474722757,
    "C.PAUTIER": -1473422600,
    "MME S.MOLLER": -1467458980,
    "M.ANDRIANTSOA RATSIMIHAH": -1461129758,
    "D.BREUX": -1455427180,
    "S.VOGT": -1450486343,
    "M.FAVRIAUX": -1448451315,
    "CEDRIC TERRY": -1443772319,
    "L.PONTOIR (S)": -1443455962,
    "JPH .DUBOIS": -1429995589,
    "S.GOUYETTE (S)": -1428692870,
    "H.BESNIER": -1422998968,
    "R. LAMY": -1410271183,
    "A.SEFIANE": -1407151618,
    "J. TRAVERS": -1402785126,
    "Tr\xC3\xA8s souple": -1383115600,
    "AUTEUIL": -1377278953,
    "G. RAFFESTIN": -1372237247,
    "G. JOUVE": -1370815283,
    "CHR.HEAD (S)": -1369317313,
    "F. DELENCLOS": -1351932138,
    "N.GUILBERT": -1327804664,
    "AJ.BAPTISTA RIBEIRO DE ABREU": -1326112351,
    "J.P. MAILLARD": -1321957767,
    "Plat": -1319571624,
    "L. DURANTET": -1315552188,
    "Y.FOUIN (S)": -1314829994,
    "CH. MARTENS": -1313955454,
    "J.F. SENET": -1313678676,
    "G. PRAT": -1306737161,
    "Guillaume JOUVE": -1303464634,
    "MME A.FABRE": -1299707054,
    "PSF LENTE": -1296584841,
    "N.CLAUDE": -1295422715,
    "F": -1292729504,
    "TH. DUCOS": -1284243537,
    "O.TRIGODET (S)": -1282168876,
    "P.GROUALLE (S)": -1274244025,
    "F. GIARD": -1263748852,
    "NEUTRE": -1259986981,
    "MME C.WHITFIELD": -1248170474,
    "MME S.PENOT": -1244325968,
    "P.CHEVIGNY DE": -1243741904,
    "A&L.FABRE (S)": -1227203196,
    "CH. LEJEUNE": -1221593696,
    "J.J. BAILLON": -1219065962,
    "P. HACHIN": -1218602477,
    "E. LINDEGREN": -1210626724,
    "G.BRAEM": -1209923494,
    "R.CH. LARUE": -1208059419,
    "L.POGGIONOVO": -1207440087,
    "EUROPEENNE_AUTOSTART": -1200351080,
    "P.ADDA (S)": -1188049234,
    "A. BUISSON": -1187754128,
    "G.PANNIER": -1179500551,
    "A. MARION": -1178175555,
    "MME Y.VOLLMER": -1177438673,
    "P. HOUEL": -1172918887,
    "Nicolas Richard BROSSARD": -1159135313,
    "A.LEMAITRE": -1152428372,
    "N. BRIDAULT": -1152339830,
    "A. ORANI": -1147140505,
    "CL. THOMAIN": -1143280647,
    "A. PLARD": -1138215682,
    "M.BRASME (S)": -1119905300,
    "MONT DE MARSAN": -1118792687,
    "Inconnu": -1114334334,
    "AURELIEN DESMARRES": -1112741498,
    "H.K. EHLERT": -1110160371,
    "St\xC3\xA9. Ent. Emmanuel ALLARD": -1107287558,
    "J.F. MARY": -1102615455,
    "B. LE BELLER": -1099521761,
    "BUTEL & BEAUNEZ (S)": -1098167072,
    "T.TRULLIER": -1097496099,
    "S. ERNAULT": -1095896248,
    "F. OUVRIE": -1094559964,
    "Th\xC3\xA9o RADOUX": -1086310437,
    "CLEMENT & HERMANS (S)": -1084831669,
    "O. JOUIN": -1078229636,
    "Ch. NICOLE": -1074131443,
    "M. MONACO": -1073641147,
    "St\xC3\xA9. Ent. R. et D. HUE": -1061728210,
    "R.FRADET (S)": -1061707820,
    "MME C.BARANDE BARBE": -1056271359,
    "TH. DUVALDESTIN": -1047683819,
    "L.SALMON": -1046955173,
    "P. GODEY": -1040524757,
    "B. CHAUVE-LAFFAY": -1037662466,
    "ALEXANDRE BODIN": -1031345220,
    "J.REVELEY": -1030124327,
    "MME J.MANOVA": -1023048001,
    "F. BLANDIN": -1020257097,
    "CH.M. BRUNEAU": -1007925496,
    "C.MARTINON": -1006667043,
    "A. COLLETTE": -1000403403,
    "E.G. BLOT": -979372761,
    "D. HEON": -975709550,
    "L. GROSSO": -973393928,
    "Mlle ST. LEPETIT": -956968913,
    "C.GUITRAUD": -945295606,
    "M. ABRIVARD": -943021434,
    "J.DELAUNAY (S)": -941032880,
    "S.CERULIS": -939695215,
    "R.SCHMIDLIN": -933095751,
    "E. PELTIER": -928268054,
    "MME N.SIGAUD": -926150671,
    "P. PLOQUIN": -922416573,
    "JUL .PHELIPPON": -921333949,
    "Nils PACHA": -920502778,
    "N. GEORGE & A. ZETTERHOLM": -918450562,
    "I.WILLIAMS": -912131918,
    "CH. MIRANDEL": -908681287,
    "St\xC3\xA9. Ent. Fabrice SOULOY": -908156403,
    "Y. LEBOURGEOIS": -906954563,
    "St\xC3\xA9. Ent. Christophe JARIEL": -903326271,
    "E. BOT": -898135141,
    "H": -896563403,
    "R. LAGADEUC": -891822104,
    "Lourd": -875342803,
    "M. BRUN": -873936921,
    "M. DUPUIS": -873615002,
    "H. MONTHULE": -866751404,
    "M.B. SVEDBERG": -865748702,
    "M. HERRAULT": -859351607,
    "MME L.SALTON": -851340686,
    "TIM.DONWORTH (S)": -842340698,
    "CH.PLISSON (S)": -835422992,
    "St\xC3\xA9. Ent. Christophe MARTENS": -825267126,
    "F.P. BOSSUET": -815795047,
    "G.MOSSE (S)": -813968180,
    "MME S.GAVILAN": -810430752,
    "M. DAOUGABEL": -806896876,
    "D.WINDRIF": -801957287,
    "G.M. BERNIER": -801915670,
    "AS&D.ALLARD (S)": -796424982,
    "P. PLASSAIS": -795926821,
    "B.MARIE": -795320961,
    "D.O'BRIEN": -792866897,
    "R.F. PERRET": -787297137,
    "M.GEISLER": -780388975,
    "J.MOISAN": -778144976,
    "CH.GOURDAIN (S)": -775681352,
    "C. CHENU": -774303230,
    "A.ORANI": -768487910,
    "M.KREBS (S)": -766678209,
    "DEFERRE_POSTERIEURS": -760089006,
    "S. PELTIER": -756682239,
    "E.LIBAUD (S)": -752731332,
    "M.J. BARCELO BISQUERRA": -750617866,
    "G. DELAUNE": -749031268,
    "B. MARIE": -747723136,
    "GAZON": -747328259,
    "Pavel TAMSIN": -747151639,
    "J.L.CL. DERSOIR": -746439260,
    "MAUQUENCHY": -736041238,
    "D&P.PROD'HOMME (S)": -733777563,
    "L. BARASSIN": -728405642,
    "C.LECOEUVRE": -722263485,
    "L.A. MARTIN": -719421817,
    "A.LUFT": -717068748,
    "P. TIJOU": -716303881,
    "A. ANDRE": -715394623,
    "O.J. ANDERSSON": -711368330,
    "J. CHAVATTE": -707966783,
    "S.G. DUPONT": -705586937,
    "St\xC3\xA9. Ent. Rodolphe DOUYERE": -703026535,
    "B. DESLANDES": -701490201,
    "M. CRIADO": -700494395,
    "BORELY": -698991248,
    "C. HERSERANT": -698216434,
    "A.SUBIAS": -695156010,
    "PE.DUBOIS (S)": -679144107,
    "G. MARIN": -669941557,
    "HANDICAP_DIVISE": -669428369,
    "P. BELLOCHE": -662516143,
    "A. MUIDEBLED": -660421895,
    "M. BROUWER": -653101231,
    "CORDE_GAUCHE": -643670829,
    "J. ROBERT": -634334356,
    "B.FLAMENT": -633503712,
    "M. GOETZ": -632724888,
    "B.FROST": -626435898,
    "G. PORZIO": -623607867,
    "M.JUSTUM": -623178686,
    "Mme LANA HENRY": -621137652,
    "S.CHUETTE": -612273912,
    "T.MARQUAND": -604898124,
    "T.CHEVILLARD": -592755307,
    "S. LALOUM": -575876332,
    "P.Y. VERVA": -572706968,
    "B. ROBIN": -571948553,
    "G. VIDAL": -569637059,
    "V.JANACEK": -566893829,
    "R.MAYEUR": -559329736,
    "MME G.NICHOLLS": -557653145,
    "V.HO": -556635651,
    "A. DE JESUS": -552083080,
    "D. JAVELLE": -546529225,
    "P. CASTEL": -544457286,
    "C.LOTOUX (S)": -543692763,
    "G. LIZEE": -542559798,
    "T.PICCONE": -539870414,
    "DEFERRE_ANTERIEURS_POSTERIEURS": -539709567,
    "J. BESCHER": -539589599,
    "L. LAMAZIERE": -534193286,
    "A.BOISBRUNET (S)": -533261625,
    "G.SIAS": -530781496,
    "CH.A. MARY": -529232253,
    "S. ROUSSELLE": -519736606,
    "A. GUARATO": -515262273,
    "MME A.BUDKA": -506555128,
    "J.P. MARMION": -502325385,
    "A. REVEILLON": -496880938,
    "MME C.ALESI": -494705867,
    "L.PLOMMEE": -488729743,
    "J.F. POPOT": -487794004,
    "St\xC3\xA9. Ent. Bernard GRASSET": -477085454,
    "J. BRUNEAU": -469396867,
    "C.GROSBOIS": -469376464,
    "B.AUDOUIN (S)": -466022078,
    "HF.DEVIN (S)": -462911931,
    "A.J. DAVID": -462601142,
    "Pierrick LE MOEL": -459922111,
    "Mme Maria TORNQVIST": -452619333,
    "MONTAUBAN VAN SWIJNDREGT": -450617043,
    "SAINT MALO": -447961895,
    "M.DELZANGLES": -445367069,
    "Mme S. RAIMOND": -444854147,
    "J.L. VERRIERE": -437611890,
    "A. THOMAS": -431259865,
    "S. BOUISSON": -427665075,
    "W. NIMCZYK": -426787700,
    "D.COTTIN (S)": -425867522,
    "A.ESTRABOL": -409763133,
    "T.VIEL": -403252417,
    "B.LOUGHNANE": -396851169,
    "R. HEMERY": -396765114,
    "L. BAUDOUIN": -393964032,
    "Mlle CL. BEILEARD": -393793833,
    "D.BONILLA (S)": -382212656,
    "P.L. DESAUNETTE": -380624918,
    "LEO ABRIVARD": -378603486,
    "R. BERGH": -374343527,
    "Joachim ELFVING": -373303718,
    "V. CABOS": -366187285,
    "Y. DREUX": -359192545,
    "S. BAUDE": -358484156,
    "PH. JULIEN": -354909955,
    "M.GERMAIN": -352351529,
    "CHERBOURG": -350350988,
    "M.SEROR (S)": -348737756,
    "CABOURG": -347334602,
    "Y. HALLAIS": -340160277,
    "P. PELLEROT": -337021605,
    "E. VARIN": -317894223,
    "D. LECROQ": -303016130,
    "C.SMEULDERS": -299467720,
    "PROTEGE_POSTERIEURS": -295267301,
    "D. PIETERS": -285664624,
    "C. DEMURO": -279841406,
    "AUTOSTART": -279000916,
    "P. DANET": -277012012,
    "PH. GAILLARD": -275500130,
    "Petri TARRIMAA": -272381519,
    "T.POCHE": -271364432,
    "N. BAZIRE": -261746549,
    "N.LE ROCH (S)": -261656695,
    "D.BRESSOU": -256402190,
    "Ch. DREUX": -249166148,
    "L.CL. ABRIVARD": -242718640,
    "R. CONGARD": -237150916,
    "A.BARON": -236416275,
    "S.KOBAYASHI (S)": -228848889,
    "T. LE BELLER": -218339226,
    "A.ZULIANI": -216682289,
    "H.R. STROMBERG": -214328371,
    "F. LAGADEUC": -188439575,
    "F. TERRY": -187803897,
    "P.SIGAUD": -174145446,
    "ST. MEUNIER": -166514740,
    "D.WATRIGANT (S)": -165401803,
    "J.P. FICHAUX": -164974585,
    "A. PEREIRA": -157906405,
    "D.SMAGA": -153200895,
    "G.BATISTIC": -136136737,
    "LE CROISE LAROCHE": -129906449,
    "J.G. VAN EECKHAUTE": -126127237,
    "M.DREAN": -126039426,
    "HA.PANTALL (S)": -117173704,
    "M.DELCHER SANCHEZ": -112175276,
    "C.LEFEBVRE": -111759605,
    "A.FOUASSIER": -109461091,
    "MME H.SAUER": -97252930,
    "S. GUARATO": -64933267,
    "E.THUEUX": -62481401,
    "M. BEZIER": -59736626,
    "D.PROVOST": -49864163,
    "THEO DUVALDESTIN": -30575314,
    "L. GABORIT": -18780214,
    "T.BREBION": -17190011,
    "A.CRASTUS": -6455344,
    "A. MERIEL": -3839495,
    "B.DE KONINCK": 7634089,
    "R. MAYEUR": 11816887,
    "FX.WEISSMEIER": 14763265,
    "M. VARIN": 22924559,
    "J. GOSSELIN": 24943849,
    "G.NAKOUZI": 29009799,
    "J. LE MER": 33987166,
    "PH. ALLAIRE": 43042401,
    "Souple": 44601495,
    "M.FOULON": 47218815,
    "M.BOUTIN (S)": 65668011,
    "Q.DEFONTAINE": 67826864,
    "P.REMOUE": 77904378,
    "MME O.ELLART": 78483933,
    "G. GELORMINI": 85012597,
    "M. GRASSET": 85782511,
    "LILIAN BERTIN": 91269953,
    "PH. DAUGEARD": 92931972,
    "G.A. POU POU": 95616459,
    "SANS_OEILLERES": 115432776,
    "C.BOUTIN (S)": 128710799,
    "G.DOLEUZE": 130008078,
    "H.MERIENNE (S)": 135558695,
    "T.LEMAGNEN": 149292377,
    "Haies": 152095889,
    "MME S.KOYUNCU": 152146275,
    "A.SUGAWARA": 155118985,
    "OEILLERES_AUSTRALIENNES": 161851497,
    "H.BLUME": 164860069,
    "P. LEVESQUE": 167154595,
    "M. ROTHENGATTER": 189584811,
    "N. VIMOND": 191283546,
    "C.FERLAND (S)": 222528756,
    "Alexis PRAT": 222733603,
    "D. BONNE": 231115356,
    "MME G.GERNAY": 239297653,
    "M.BERTO": 240942511,
    "T.EL MAYMOUNY": 241624530,
    "MME I.PACAULT": 247112003,
    "CH. ERIKSSON": 261860884,
    "CL. DUVALDESTIN": 264578520,
    "W. VAN DER ZWAAN": 269300705,
    "MME M.DESVAUX": 279338651,
    "MME F.JACOBS": 283643842,
    "M.A. BOVAY": 286059226,
    "J.CHARRON": 286541156,
    "J. KOUBICHE": 289598326,
    "S.E. PASQUIER": 295004247,
    "LISIEUX": 312704258,
    "M.BARZALONA": 316591327,
    "J. VANMEERBECK": 319912665,
    "MME V.HEAD": 327383273,
    "A.COELHO": 328602335,
    "G.ARIZKORRETA ELOSEGUI": 332417393,
    "M. BIZOUX": 332625471,
    "DEAUVILLE": 336401813,
    "M.GUYON": 341062758,
    "M.CALBRIX": 342601620,
    "L.M. DAVID": 343994591,
    "PORNICHET": 344887012,
    "N. LEMETAYER": 348794773,
    "HANDICAP": 349424195,
    "Mlle V.M. GOETZ": 350442991,
    "M. LEBREC": 352807704,
    "C&Y.LERNER (S)": 356779457,
    "D. CHERBONNEL": 358472444,
    "PSF": 363330566,
    "N.BELLANGER (S)": 369132083,
    "C.FEY (S)": 373528472,
    "Q. DEFONTAINE": 376162685,
    "A.GAVILAN": 382670222,
    "A. MADAMET": 419379440,
    "P. DESSARTRE": 424264488,
    "R. MOURLON": 427182203,
    "NEGATIF": 439723100,
    "P. CIMAROSTI": 447658309,
    "SOURDEAU DE BEAUREGARD (S": 456861212,
    "C. TRAVERT": 459996747,
    "J.M. BAUDOUIN": 468406875,
    "L.ZULIANI": 469652980,
    "P. GESRET": 471145548,
    "J.B. LEMOINE": 476235183,
    "W. BIGEON": 491420701,
    "STRASBOURG": 493912443,
    "E.LECOIFFIER": 493965523,
    "CH. DAGNICOURT": 505892355,
    "M.MARQUETTE": 506129717,
    "R. JAJOLET": 507990458,
    "J. UNTERSTEINER": 518085780,
    "M. SASSIER": 523105537,
    "M. CHAMPENOIS": 525718205,
    "E. DE JESUS": 529725054,
    "A.G. MAILLARD": 530310222,
    "M.PITART": 533187858,
    "Q. MACHET": 538261107,
    "BR.LE CLERC": 541699688,
    "MME E.CURY": 543133219,
    "Trot attel\xC3\xA9": 543962101,
    "D. LOCQUENEUX": 550047705,
    "MME N.MOONS": 552172746,
    "C.DEMURO": 565770496,
    "A.A. CHAVATTE": 570513299,
    "Edoardo LOCCISANO": 585776706,
    "F. DESMIGNEUX": 590292698,
    "O.MURPHY": 592381479,
    "E.HARDOUIN": 594407149,
    "F.BAYLE": 604780384,
    "M. PANTIC": 605487779,
    "FH.GRAFFARD (S)": 609011267,
    "KR.BURKE": 609874763,
    "T.SPEICHER": 610814746,
    "A.MOLINS": 616102442,
    "Mme G. MASSCHAELE": 621314294,
    "Q. CHAUVE-LAFFAY": 630195220,
    "A. LAURENT": 630550113,
    "St\xC3\xA9. Ent. Anthony TINTILLIER": 636546177,
    "D. BROHIER": 637194576,
    "V. RENAULT": 638437628,
    "L. PITON": 642091279,
    "E.MIKHALIDES (S)": 644484896,
    "P.A. RYNWALT-BOULARD": 653412287,
    "L. ROELENS": 657064678,
    "A.BADEL": 659647248,
    "TH. RAFFIN": 673100159,
    "J. WESTHOLM": 674463151,
    "P.PH. PLOQUIN": 679369624,
    "H.BOUTIN": 681302475,
    "N.LE ROCH": 683102552,
    "NATIONALE": 690885259,
    "N.CAULLERY": 698489018,
    "A.MURPHY (S)": 704119183,
    "EUROPEENNE": 704646552,
    "Steeple-chase": 714764174,
    "F.LEFEBVRE": 714926177,
    "TH. LEVESQUE": 715086029,
    "S.SMRCZEK": 715457177,
    "Antoine LHERETE": 718280080,
    "F. LEDOUX": 719917926,
    "L. KOUBICHE": 722321112,
    "L.GALLO": 722463570,
    "E. BOUYER": 726770290,
    "F.MULA": 729633140,
    "Y. DESMET": 730421824,
    "Mme CL. DESMONTILS": 731102274,
    "V. LEBARQUE": 736859728,
    "P&C.PELTIER (S)": 737024948,
    "G.R. HUGUET": 737906497,
    "A.BOTTI (S)": 738210436,
    "GROUPE_I": 742747014,
    "R. BOT": 748574916,
    "A. LAMY": 753919463,
    "M.RULEC (S)": 755570581,
    "T. PICCONE": 759229033,
    "D. ARMELLINI": 759320376,
    "M.LERNER": 760308132,
    "T. BEAUVAIS": 760549333,
    "M.NIESLANIK": 764374165,
    "St\xC3\xA9. Ent. Gr\xC3\xA9gory THOREL": 767454285,
    "A.CARRASCO SANCHEZ": 776995911,
    "F.BRESSON (S)": 783831149,
    "Nicolas DEVIGNE": 806102643,
    "CH. BIGEON": 807544290,
    "JOEL HALLAIS": 809392802,
    "C.PACAUT": 839734837,
    "G.TROLLEY DE PREVAUX": 843352404,
    "A.MADAMET": 844293262,
    "Z.KOPLIK": 849070968,
    "A.WATRIGANT (S)": 849933725,
    "A.COUPU": 854345622,
    "G.HERNON (S)": 860730408,
    "LA CAPELLE": 861469931,
    "R.CHOTARD": 900413548,
    "G. LESSIEU": 903709908,
    "A. RENARD": 915716377,
    "Markus B SVEDBERG": 919651726,
    "St\xC3\xA9. Ent. Jonathan VANMEERBECK": 936117764,
    "Mme Jasmine ISING": 942970143,
    "A. BARRIER": 950448405,
    "M. GERGOUIL": 953144407,
    "JULIEN RAFFESTIN": 958153083,
    "PROTEGE_ANTERIEURS_POSTERIEURS": 962151933,
    "S.PASQUIER": 971563806,
    "E.VERHESTRAETEN": 971703989,
    "Bon": 974273719,
    "R. COPPENS": 980232336,
    "J.LEROY": 984518068,
    "AGEN LA GARENNE": 995118919,
    "ARGENTAN": 995692202,
    "D.SANTIAGO": 997069749,
    "R.AVIAL LOPEZ": 997737589,
    "A. LHERETE": 999096217,
    "E. LETOUZE": 1002221659,
    "F. RETAUX": 1032056025,
    "P.LE DIGABEL": 1034534617,
    "N. PERRON": 1044863244,
    "Y. HAMON": 1053782180,
    "B. COPPENS": 1058015226,
    "J.R. DELLIAUX": 1061104186,
    "M.PROTTI": 1067005700,
    "SAINT-CLOUD": 1069732332,
    "A.SUBORICS": 1080732468,
    "St\xC3\xA9. Ent. Beno\xC3\xAEt BARASSIN": 1090778900,
    "MME M.SCANDELLA-LACAILLE": 1091706431,
    "L.BRECHET": 1102269713,
    "G. GILLOT": 1107956179,
    "E. ALLARD": 1130488541,
    "J.ET. THUET": 1132846685,
    "M": 1134866413,
    "BEAUMONT DE LOMAGNE": 1135961423,
    "F. NIVARD": 1136317300,
    "D. GARCIAS": 1136635916,
    "T.BACHELOT": 1136835804,
    "H.SHIMIZU": 1139005634,
    "K. BUSNEL": 1140378123,
    "JESUS": 1141666259,
    "S.EVENO": 1142590854,
    "B. LEFEVRE": 1148431815,
    "J. CUOQ": 1153542363,
    "D.F. GAUDIN": 1157750223,
    "E.CLAYEUX (S)": 1167315265,
    "F.CHAPPET (S)": 1171129286,
    "Lucka STAEL": 1178497770,
    "N.M..LOPES DUARTE": 1187902623,
    "M. MOTTIER": 1190336313,
    "TH. BRIAND": 1195340151,
    "ENGHIEN": 1196404175,
    "NANTES": 1209212268,
    "J.MOUTARD": 1209663425,
    "C. MEGISSIER": 1209752928,
    "J.BURKE": 1213981528,
    "VICHY": 1214849546,
    "D.UBEDA": 1216583464,
    "E. RAFFIN": 1217200251,
    "AP.O'BRIEN": 1218819068,
    "F. LAMARE": 1220642423,
    "Vitale CIOTOLA": 1220826603,
    "MME C.HERISSON DE BEAUVOIR": 1231228478,
    "O.ANDIGNE": 1233412104,
    "W.MENUET (S)": 1234902365,
    "A.FABRE (S)": 1235074413,
    "L. PESCHET": 1236017448,
    "B. RUET": 1249181394,
    "J.NICOLEAU": 1252024222,
    "V. CIOTOLA": 1252689706,
    "F.GILES": 1271114557,
    "N.LEENDERS": 1275125512,
    "J. VAN DEN PUTTE JR.": 1281104972,
    "A.GAUTRON": 1286861833,
    "K. LEBLANC": 1291273409,
    "A.DUBREUIL": 1292450431,
    "MF.WEISSMEIER": 1293458508,
    "MME S.GEFFRIAUD": 1294099630,
    "Y. LACOMBE": 1296446619,
    "Y.BONNEFOY (S)": 1300652430,
    "I.MENDIZABAL": 1302168393,
    "MME A.WATTEL": 1312832787,
    "O. RAFFIN": 1315818936,
    "B. BOURGOIN": 1324935022,
    "A.SCHUTZ (S)": 1327691746,
    "J.REYNIER (S)": 1333053856,
    "Marco BORTOLOTTI": 1342648203,
    "W.BUICK": 1355500247,
    "RC.MONTENEGRO": 1365697003,
    "A. RANDON": 1366668584,
    "M.CESANDRI (S)": 1373886160,
    "L.BAILS": 1374700190,
    "P.OLAVE VALDIVIELSO": 1385442790,
    "C. HERIVAUX": 1388693019,
    "J.ANDREU (S)": 1390444735,
    "R.MANGIONE": 1407392015,
    "S.RICHTER": 1408542247,
    "CHANTILLY": 1415716464,
    "F.FORESI": 1420808647,
    "FX.BELVISI": 1424044179,
    "M. AUVRAY": 1424548189,
    "D.MELE (S)": 1428998039,
    "PROTEGE_ANTERIEURS": 1433214130,
    "L.PHILIPPERON": 1450344584,
    "PC.BOUDOT": 1458810554,
    "David PERSSON": 1460849098,
    "G. GERVAIS": 1462903483,
    "M. LEGROS": 1474048068,
    "T. OUVRIE": 1474415265,
    "JC.ROUGET (S)": 1475436292,
    "S.TWISTON-DAVIES": 1477614760,
    "S. HARDY": 1484436554,
    "CAEN": 1486700793,
    "INTERNATIONALE": 1490476246,
    "C. BUHIGNE": 1494948419,
    "GUILLAUME MARTIN": 1507802630,
    "P.F. DE GRAVE": 1512021895,
    "Mlle M. LE BOURHIS": 1514162850,
    "X.BLANCHET (S)": 1514250432,
    "G.MASURE": 1523044024,
    "A.PH. GRIMAULT": 1525102052,
    "M.NIGGE (S)": 1533900553,
    "P.QUINTON (S)": 1537184259,
    "A. DREUX": 1545105612,
    "GAB.LEENDERS (S)": 1545879934,
    "L. BAUDRON": 1549310550,
    "P.COTTIER": 1568061724,
    "L.ROUSSEL": 1573283552,
    "M. IZZO": 1588036179,
    "V. MARTENS": 1595611896,
    "A. GENDROT": 1595795146,
    "F.VERON": 1606417722,
    "Aur\xC3\xA9lien DESMARRES": 1611603742,
    "J.ET. LE BEC": 1620995999,
    "G. DELACOUR": 1629199665,
    "MME V.DISSAUX": 1633500738,
    "St. PROVOOST": 1633712572,
    "M. DUDOUIT": 1635325815,
    "Mme F.F. BERTRAND": 1651803629,
    "CP.LEMAIRE": 1652456131,
    "S.LABATE (S)": 1653340619,
    "JV.TOUX": 1654057531,
    "W.HICKST": 1662647688,
    "J.M. CHAINEUX": 1666526854,
    "L.GADBIN (S)": 1668186239,
    "TH. DROMIGNY": 1675480261,
    "Christophe JARIEL": 1688083046,
    "LES SABLES D OLONNE": 1688156488,
    "A.SPANU": 1690781675,
    "MME S.LANSLOTS": 1693719927,
    "D. BROUWER": 1696388032,
    "J. DAHLMAN": 1702339278,
    "K.NABET": 1702367160,
    "L. LERENARD": 1711685675,
    "F. SENET": 1714790247,
    "G.RE": 1729106972,
    "J. MERER": 1730365354,
    "MME J.LE STANG": 1738544892,
    "F.MONNIER (S)": 1740544867,
    "Mme Celestine CORTY": 1745635977,
    "J.PHELIPPE": 1760734959,
    "H.GHABRI": 1761299899,
    "INCONNU": 1767544929,
    "S. OLIVIER": 1776891841,
    "J.L. DERSOIR": 1783553918,
    "TH. RAFFEGEAU": 1785885530,
    "P.DECOUZ (S)": 1801198943,
    "P.E. COLLARD": 1805324880,
    "V.LUKA": 1808035601,
    "R. POJASEK": 1808276068,
    "S.WATTEL (S)": 1813118698,
    "N.PERRET (S)": 1820246911,
    "A.WERLE": 1829000220,
    "G.BIETOLINI": 1832854811,
    "M.GUARNIERI": 1865689957,
    "S. ROGER": 1869746239,
    "CH. MOTTIER": 1875557505,
    "OA.ANAYA": 1887680357,
    "Y. HENRY": 1893182284,
    "TH. COULON": 1894618857,
    "J.PH. DUBOIS": 1902602026,
    "Collant": 1902721762,
    "B.LESTRADE": 1906516004,
    "G.V. GUNDERSEN": 1907534900,
    "K.PLISSON": 1907990134,
    "PIER.MENARD": 1913032066,
    "R.THOMAS": 1915018452,
    "W. PLAIRE": 1915593279,
    "P.BAZIRE": 1919157541,
    "J.BOISNARD (S)": 1944182478,
    "G.GUEDJ-GAY": 1952123450,
    "CORDE_DROITE": 1953404898,
    "D.ARTU (S)": 1954655832,
    "A. WIELS": 1964029609,
    "J.PARIZE": 1964292104,
    "R. MARTY": 1967315635,
    "A. ABRIVARD": 1969903419,
    "J.H. TREICH": 1974649591,
    "Mme Emeline DESMIGNEUX": 1982933849,
    "MME A.KARKOSA": 1983075410,
    "J.PH. MONCLIN": 1983299877,
    "N.VERGNE (S)": 1984407917,
    "N. PACHA": 1995661195,
    "A.COUETIL (S)": 2011790553,
    "Thibaud DELAPLACE": 2016313645,
    "J. DUBREIL": 2017650484,
    "V. VIEL": 2023624306,
    "E.PUILLET-RODA": 2028953092,
    "P&J.BRANDT (S)": 2034104494,
    "G. D'HAENENS": 2034771425,
    "J.RAJA": 2036648103,
    "G. LENAIN": 2048083746,
    "Mme N. VIEL-PIERRE": 2050638402,
    "A.HAMELIN": 2058931019,
    "L.BOISSEAU": 2063233262,
    "Mme Barbara GUENET": 2067972010,
    "C.PETERSCHMITT": 2069306383,
    "J.M. BAZIRE": 2075622761,
    "A. REBECHE": 2076494974,
    "A. POPOT": 2076943248,
    "A. HENARD": 2077772419,
    "P.SOGORB": 2086016420,
    "CHAILLE-CHAILLE & PAMART": 2089688846,
    "F.ROHAUT (S)": 2090259250,
    "B. MICHARDIERE": 2094639772,
    "G. BEAUFILS": 2094935668,
    "Stalles": 2101440173,
    "TH. LAMARE": 2105331094,
    "A. HUBERT": 2108746927,
    "F.BELLEMERE": 2117352622,
    "ARNAUD DESMOTTES": 2123111286,
    "A. CHAVATTE": 2125999306,
    "C.SOUMILLON": 2134056837,
    "MME I.JANACKOVA KOPLIKOVA": 2136072775,
    "B. HARDY": 2138165815,
}


def hash_uint64(string):
    return cat_features_hashes.get(str(string), 0x7fFFffFF)


### Applicator for the CatBoost model
def apply_catboost_model_multi(float_features, cat_features=[], ntree_start=0, ntree_end=catboost_model.tree_count):
    """
    Applies the model built by CatBoost.

    Parameters
    ----------

    float_features : list of float features

    cat_features : list of categorical features
        You need to pass float and categorical features separately in the same order they appeared in train dataset.
        For example if you had features f1,f2,f3,f4, where f2 and f4 were considered categorical, you need to pass here float_features=f1,f3, cat_features=f2,f4


    Returns
    -------
    predictions : list of formula values for the model and the features

    """
    if ntree_end == 0:
        ntree_end = catboost_model.tree_count
    else:
        ntree_end = min(ntree_end, catboost_model.tree_count)

    model = catboost_model

    assert len(float_features) >= model.float_feature_count
    assert len(cat_features) >= model.cat_feature_count

    # Binarise features
    binary_features = [0] * model.binary_feature_count
    binary_feature_index = 0

    for i in range(len(model.float_feature_borders)):
        if len(model.float_feature_borders[i]) > 0:
            for border in model.float_feature_borders[i]:
                binary_features[binary_feature_index] += 1 if (float_features[model.float_features_index[i]] > border) else 0
            binary_feature_index += 1
    transposed_hash = [0] * model.cat_feature_count
    for i in range(model.cat_feature_count):
        transposed_hash[i] = hash_uint64(cat_features[i])

    if len(model.one_hot_cat_feature_index) > 0:
        cat_feature_packed_indexes = {}
        for i in range(model.cat_feature_count):
            cat_feature_packed_indexes[model.cat_features_index[i]] = i
        for i in range(len(model.one_hot_cat_feature_index)):
            cat_idx = cat_feature_packed_indexes[model.one_hot_cat_feature_index[i]]
            hash = transposed_hash[cat_idx]
            if len(model.one_hot_hash_values[i]) > 0:
                for border_idx in range(len(model.one_hot_hash_values[i])):
                    binary_features[binary_feature_index] |= (1 if hash == model.one_hot_hash_values[i][border_idx] else 0) * (border_idx + 1)
                binary_feature_index += 1

    if hasattr(model, 'model_ctrs') and model.model_ctrs.used_model_ctrs_count > 0:
        ctrs = [0.] * model.model_ctrs.used_model_ctrs_count;
        calc_ctrs(model.model_ctrs, binary_features, transposed_hash, ctrs)
        for i in range(len(model.ctr_feature_borders)):
            for border in model.ctr_feature_borders[i]:
                binary_features[binary_feature_index] += 1 if ctrs[i] > border else 0
            binary_feature_index += 1

    # Extract and sum values from trees
    results = [0.0] * model.dimension
    tree_splits_index = 0
    current_tree_leaf_values_index = 0
    for tree_id in range(ntree_start, ntree_end):
        current_tree_depth = model.tree_depth[tree_id]
        index = 0
        for depth in range(current_tree_depth):
            border_val = model.tree_split_border[tree_splits_index + depth]
            feature_index = model.tree_split_feature_index[tree_splits_index + depth]
            xor_mask = model.tree_split_xor_mask[tree_splits_index + depth]
            index |= ((binary_features[feature_index] ^ xor_mask) >= border_val) << depth
        results = [result + delta for result, delta in zip(results, model.leaf_values[current_tree_leaf_values_index + index])]
        tree_splits_index += current_tree_depth
        current_tree_leaf_values_index += (1 << current_tree_depth)
    return [model.scale * res + bias for res, bias in zip(results, model.biases)]


def apply_catboost_model(float_features, cat_features=[], ntree_start=0, ntree_end=catboost_model.tree_count):
    """
    Applies the model built by CatBoost.

    Parameters
    ----------

    float_features : list of float features

    cat_features : list of categorical features
        You need to pass float and categorical features separately in the same order they appeared in train dataset.
        For example if you had features f1,f2,f3,f4, where f2 and f4 were considered categorical, you need to pass here float_features=f1,f3, cat_features=f2,f4


    Returns
    -------
    predictions : single (first) formula value for the model and the features

    """
    return apply_catboost_model_multi(float_features, cat_features, ntree_start, ntree_end)[0]
