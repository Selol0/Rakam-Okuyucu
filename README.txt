Rakam Okuyucu
CNN , YSA ve OTSU gibi metodlarla el yazısı olarak yazılmış sayıların dijital ortamda okunması ve toplama işlemine tabi tutulmasını yürüten proje.

Kurulum için gerekli olan workspace ve diller requirements.txt dosyasında mevcuttur.

HIZLI KURULUM 
pip install -r requirements.txt

Çalıştırma
cd src
python train.py
python thresholds.py ../test_images/ornek3.jpg
python predict.py ../test_images/ornek3.jpg 

Sonuçlar 
python predict.py ../test_images/ornek3.jpg adaptive YSA -----> Okunan sayılar: 143 + 573 = 716
python predict.py ../test_images/ornek3.jpg adaptive CNN_avg -----> Okunan sayılar: 143 + 573 = 716
python predict.py ../test_images/ornek3.jpg adaptive CNN_max_aug -----> Okunan sayılar: 149 + 573 = 722
python predict.py ../test_images/ornek3.jpg otsu -----> Okunan sayılar: 149 + 573 = 722

Yorumlar ve Çıkarımlar 
test_images dosyasının içinde mevcut olan 3 örnek resimden ilk ikisi bilerek hatalı ögelere sahip şekilde eklenmiştir ilk fotoğraf gölgeli ve yatay sonuç hatalı , ikinci fotoğraf yatay ama gölgesiz sonuç yine hatalı , üçüncü fotoğraf ise dikey ve gölgesiz modelin çalışması için uygun ve sonuçlar beklendiği gibi.
