import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'dr_api.dart';

// Where the server is:
//  - Android emulator on the same PC:  http://10.0.2.2:8000
//  - Real phone on the same Wi-Fi:     http://<your PC's IP>:8000   (e.g. http://192.168.1.20:8000)
//  - Server running on Colab:          the https://....trycloudflare.com address it prints
const String kBaseUrl = 'http://10.0.2.2:8000';
const String? kApiKey = null; // or the same string you set as DR_API_KEY

void main() => runApp(const DrApp());

class DrApp extends StatelessWidget {
  const DrApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'DR Screening',
      theme: ThemeData(colorSchemeSeed: Colors.teal, useMaterial3: true),
      home: const ScreeningPage(),
    );
  }
}

class ScreeningPage extends StatefulWidget {
  const ScreeningPage({super.key});

  @override
  State<ScreeningPage> createState() => _ScreeningPageState();
}

class _ScreeningPageState extends State<ScreeningPage> {
  final DrApi api = DrApi(kBaseUrl, apiKey: kApiKey);
  final ImagePicker picker = ImagePicker();
  Uint8List? original;
  DrResult? result;
  String? error;
  bool busy = false;

  Future<void> pick(ImageSource source) async {
    final file = await picker.pickImage(source: source, maxWidth: 2048);
    if (file == null) return;
    final bytes = await file.readAsBytes();
    if (!mounted) return;
    setState(() {
      original = bytes;
      result = null;
      error = null;
      busy = true;
    });
    try {
      final r = await api.predict(bytes, file.name);
      if (!mounted) return;
      setState(() => result = r);
    } catch (e) {
      if (!mounted) return;
      setState(() => error = e.toString());
    } finally {
      if (mounted) setState(() => busy = false);
    }
  }

  Color actionColor(DrResult r) {
    if (!r.gradable) return Colors.orange.shade100;
    if (r.action == 'Refer urgently') return Colors.red.shade100;
    if (r.action == 'Refer') return Colors.amber.shade100;
    return Colors.green.shade100;
  }

  Widget resultCard(DrResult r) {
    if (!r.gradable) {
      return Card(
        color: actionColor(r),
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Text(r.message, style: Theme.of(context).textTheme.bodyLarge),
        ),
      );
    }
    return Card(
      color: actionColor(r),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text('Grade ${r.grade}: ${r.gradeName}',
                style: Theme.of(context).textTheme.titleLarge),
            const SizedBox(height: 4),
            Text('Advice: ${r.action}',
                style: Theme.of(context).textTheme.titleMedium),
            const SizedBox(height: 8),
            Text(
                'Referral score ${(r.referralScore ?? 0).toStringAsFixed(2)}   |   '
                'Confidence ${((r.confidence ?? 0) * 100).toStringAsFixed(0)}%'),
            if (r.lowConfidence)
              const Padding(
                padding: EdgeInsets.only(top: 6),
                child: Text('Low confidence: a clinician must look at this one.',
                    style: TextStyle(fontWeight: FontWeight.bold)),
              ),
            if (r.message.isNotEmpty)
              Padding(
                  padding: const EdgeInsets.only(top: 8), child: Text(r.message)),
            if (r.heatmap != null) ...[
              const SizedBox(height: 12),
              const Text('Where the model looked'),
              const SizedBox(height: 4),
              Image.memory(r.heatmap!, height: 260),
            ],
            const SizedBox(height: 12),
            Text(r.disclaimer, style: Theme.of(context).textTheme.bodySmall),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('DR Screening (research prototype)')),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          Row(
            children: [
              Expanded(
                child: FilledButton.icon(
                  onPressed: busy ? null : () => pick(ImageSource.gallery),
                  icon: const Icon(Icons.photo_library),
                  label: const Text('Choose fundus photo'),
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: OutlinedButton.icon(
                  onPressed: busy ? null : () => pick(ImageSource.camera),
                  icon: const Icon(Icons.camera_alt),
                  label: const Text('Camera'),
                ),
              ),
            ],
          ),
          const SizedBox(height: 4),
          const Text(
              'The camera option only makes sense with a smartphone fundus attachment. '
              'A normal photo of an eye does not show the retina.',
              style: TextStyle(fontSize: 12)),
          const SizedBox(height: 16),
          if (original != null) Image.memory(original!, height: 220),
          if (busy)
            const Padding(
              padding: EdgeInsets.all(24),
              child: Center(child: CircularProgressIndicator()),
            ),
          if (error != null)
            Padding(
              padding: const EdgeInsets.only(top: 12),
              child: Text(error!, style: const TextStyle(color: Colors.red)),
            ),
          if (result != null) resultCard(result!),
        ],
      ),
    );
  }
}
