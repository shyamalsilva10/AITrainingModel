import { Component } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { CommonModule } from '@angular/common';
import { HttpClient, HttpClientModule } from '@angular/common/http';

@Component({
  selector: 'app-dashboard',
  standalone: true,
  imports: [CommonModule, FormsModule, HttpClientModule],
  templateUrl: './dashboard.html',
  styleUrls: ['./dashboard.css']
})

export class DashboardComponent {
  productType: string = '';
  area: number | null = null;
  result: any;

  constructor(private http: HttpClient) {}

  submitForm() {
    const payload = {
      district: this.productType,
      area: this.area
    };

    this.http.post('http://127.0.0.1:8000/recommend', payload)
      .subscribe({
        next: (response: any) => {
          debugger;
          this.result = response.recommended_crop.crop; // Adjust depending on your API response
        },
        error: (err) => {
          console.error('API Error:', err);
          this.result = 'Error fetching prediction';
        }
      });
  }
}
