import 'dart:convert';
import 'dart:typed_data';
import 'package:http/http.dart' as http;

/// One result from POST /predict (or the `result` part of a stored screening).
class DrResult {
  final bool gradable; // false = image too poor, ask for a retake
  final int? grade; // 0 to 4
  final String? gradeName;
  final bool? referable; // grade 2 or higher (using the frozen safety threshold)
  final String action; // Rescreen / Refer / Refer urgently / Retake the photo
  final double? referralScore;
  final double? confidence;
  final bool lowConfidence;
  final List<double> gradeProbs;
  final Uint8List? heatmap; // JPEG bytes, show with Image.memory
  final String message;
  final String disclaimer;

  DrResult.fromJson(Map<String, dynamic> j)
      : gradable = j['gradable'] as bool,
        grade = j['grade'] as int?,
        gradeName = j['grade_name'] as String?,
        referable = j['referable'] as bool?,
        action = (j['action'] ?? '') as String,
        referralScore = (j['referral_score'] as num?)?.toDouble(),
        confidence = (j['confidence'] as num?)?.toDouble(),
        lowConfidence = (j['low_confidence'] ?? false) as bool,
        gradeProbs = ((j['grade_probs'] ?? []) as List)
            .map((e) => (e as num).toDouble())
            .toList(),
        heatmap = j['heatmap_b64'] == null
            ? null
            : base64Decode(j['heatmap_b64'] as String),
        message = (j['message'] ?? '') as String,
        disclaimer = (j['disclaimer'] ?? '') as String;
}

/// Thin client for server.py.
class DrApi {
  final String baseUrl; // e.g. http://10.0.2.2:8000 (Android emulator -> your PC)
  final String? apiKey; // only if you set DR_API_KEY on the server

  DrApi(this.baseUrl, {this.apiKey});

  Map<String, String> get _headers =>
      apiKey == null ? <String, String>{} : {'X-API-Key': apiKey!};

  Future<dynamic> _send(http.MultipartRequest req) async {
    req.headers.addAll(_headers);
    final streamed = await req.send().timeout(const Duration(seconds: 120));
    final body = await streamed.stream.bytesToString();
    if (streamed.statusCode != 200) {
      throw Exception('Server error ${streamed.statusCode}: $body');
    }
    return jsonDecode(body);
  }

  Future<dynamic> _get(String path) async {
    final res = await http
        .get(Uri.parse('$baseUrl$path'), headers: _headers)
        .timeout(const Duration(seconds: 30));
    if (res.statusCode != 200) {
      throw Exception('Server error ${res.statusCode}: ${res.body}');
    }
    return jsonDecode(res.body);
  }

  /// Is the server up and which model is loaded?
  Future<Map<String, dynamic>> health() async =>
      (await _get('/health')) as Map<String, dynamic>;

  /// Grade one photo without storing anything.
  Future<DrResult> predict(Uint8List bytes, String filename) async {
    final req = http.MultipartRequest('POST', Uri.parse('$baseUrl/predict'))
      ..files.add(
          http.MultipartFile.fromBytes('file', bytes, filename: filename));
    final json = await _send(req) as Map<String, dynamic>;
    return DrResult.fromJson(json);
  }

  /// Store a screening for clinician review. [patientId] must be an anonymous
  /// code such as P-0042 (letters, digits, - and _ only). [eye] is left or right.
  /// Returns the stored record: id, status, result, ...
  Future<Map<String, dynamic>> createScreening(
      String patientId, String eye, Uint8List bytes, String filename) async {
    final req = http.MultipartRequest('POST', Uri.parse('$baseUrl/screenings'))
      ..fields['patient_id'] = patientId
      ..fields['eye'] = eye
      ..files.add(
          http.MultipartFile.fromBytes('file', bytes, filename: filename));
    return (await _send(req)) as Map<String, dynamic>;
  }

  /// status: 'pending_review', 'reviewed' or 'retake' (null = all).
  Future<List<dynamic>> listScreenings({String? status}) async {
    final q = status == null ? '' : '?status=$status';
    return (await _get('/screenings$q')) as List<dynamic>;
  }

  /// Clinician confirms or changes the grade.
  Future<Map<String, dynamic>> review(String id, int grade,
      {String notes = ''}) async {
    final res = await http
        .post(Uri.parse('$baseUrl/screenings/$id/review'),
            headers: {..._headers, 'Content-Type': 'application/json'},
            body: jsonEncode({'clinician_grade': grade, 'notes': notes}))
        .timeout(const Duration(seconds: 30));
    if (res.statusCode != 200) {
      throw Exception('Server error ${res.statusCode}: ${res.body}');
    }
    return jsonDecode(res.body) as Map<String, dynamic>;
  }

  /// Heatmap of a stored screening. With an API key you cannot put this URL in
  /// Image.network without the header: pass headers: api.imageHeaders.
  String heatmapUrl(String id) => '$baseUrl/screenings/$id/heatmap';
  Map<String, String> get imageHeaders => _headers;
}
